"""Loopback chat gateway for local GGUF and MLX models."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from http import HTTPStatus
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit

from .parameters import (
    ALL_PARAM_KEYS,
    LOAD_KEYS,
    SettingsStore,
    merge_chat_and_request,
    native_context_length,
    split_load_options,
    translate_generation_payload,
    truncate_messages,
)

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css"), "/hub.js": ("hub.js", "text/javascript"),
          "/hub.css": ("hub.css", "text/css"), "/server.js": ("server.js", "text/javascript"),
          "/server.css": ("server.css", "text/css"), "/params.js": ("params.js", "text/javascript"),
          "/params.css": ("params.css", "text/css")}


class ClientInputError(ValueError):
    """Client-fixable request validation or context-limit error returning HTTP 400."""


def reject_json_constant(value):
    raise ValueError(f"Invalid number: {value}")


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    backend: str
    path: Path
    ssd: dict | None = None
    available: bool = True
    reason: str | None = None
    native_context: int | None = None

    def describe(self):
        return {"id": self.id, "name": self.name, "backend": self.backend, "ssd": self.ssd,
                "available": self.available, "reason": self.reason, "native_context": self.native_context}


def hub_manifest(path, directory):
    """Find download provenance without depending on remote model code."""
    parent = path if path.is_dir() else path.parent
    while parent.is_relative_to(directory) and parent != directory:
        manifest = parent / ".lmengine-hub.json"
        if manifest.is_file() and not manifest.is_symlink():
            try:
                data = json.loads(manifest.read_text())
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                pass
        parent = parent.parent
    return {}


def checkpoint_name(path, directory):
    provenance = hub_manifest(path, directory)
    name = provenance.get("repo_id") or path.name
    quant = provenance.get("quantization")
    return str(name) + (f" · {quant}" if quant else "")


def discover(directory, native_backend):
    directory = Path(directory).resolve()
    library = {}
    for path in sorted(directory.rglob("*.gguf")):
        if any(part.startswith(".") for part in path.relative_to(directory).parts):
            continue
        shard = re.search(r"-(\d{5})-of-\d{5}\.gguf$", path.name)
        if shard and shard[1] != "00001":
            stem = path.name[:shard.start()]
            suffix = shard.group(0).split("-of-", 1)[1]
            siblings = sorted(path.parent.glob(f"{stem}-?????-of-{suffix}"))
            if siblings and path != siblings[0]:
                continue
        if (not path.is_file() or
                "mmproj" in path.name.lower() or path.name.lower().startswith("mtp-")):
            continue
        ident = "gguf/" + path.relative_to(directory).as_posix()
        try:
            from .ssd import metadata
            ssd = metadata(path)
        except (ValueError, OSError, ImportError):
            ssd = {"eligibleMoE": False, "reason": "SSD capability metadata is unavailable"}
        provenance = hub_manifest(path, directory)
        name = f"{provenance['repo_id'].rsplit('/', 1)[-1]} · {path.stem}" if isinstance(provenance.get("repo_id"), str) else path.stem
        library[ident] = Model(ident, name, native_backend, path, ssd)
    if platform.system() == "Darwin" and platform.machine() == "arm64" and importlib.util.find_spec("mlx_lm"):
        for config in sorted(directory.rglob("config.json")):
            path = config.parent
            if any(part.startswith(".") for part in path.relative_to(directory).parts):
                continue
            # Legacy exports can omit littlebit_config.json while recording quant_mod in config.json.
            try:
                data = json.loads(config.read_text())
                if not isinstance(data, dict):
                    continue
                is_littlebit = (path / "littlebit_config.json").is_file() or data.get("quant_mod") == "LittleBitLinear"
                quant = data.get("quantization")
                is_mlx = hub_manifest(path, directory).get("format") == "mlx" or (
                    isinstance(quant, dict) and "bits" in quant and "group_size" in quant)
            except (OSError, ValueError):
                continue
            has_weights = any((path / fn).is_file() for fn in ("model.safetensors", "model.safetensors.index.json",
                              "pytorch_model.bin", "pytorch_model.bin.index.json", "model_state.pt"))
            if (is_littlebit or is_mlx) and (has_weights or (is_mlx and any(path.glob("model-*.safetensors")))):
                ident = "mlx/" + path.relative_to(directory).as_posix()
                library[ident] = Model(ident, checkpoint_name(path, directory), "mlx", path)
    # These explicit adapters use local reference implementations on CPU/CUDA.
    for config in sorted(directory.rglob("config.json")):
        path = config.parent
        if any(part.startswith(".") for part in path.relative_to(directory).parts):
            continue
        try:
            data = json.loads(config.read_text())
            if not isinstance(data, dict):
                continue
            model_type = data.get("model_type")
            if not isinstance(model_type, str):
                continue
            if "based.models." in json.dumps(data.get("mixer", {})):
                model_type = "based"
        except (OSError, ValueError):
            continue
        coconut = path / "coconut_config.json"
        if model_type == "gemma4" and coconut.is_file() and (path / "coconut_gemma.py").is_file() and (path / "model.safetensors").is_file():
            try:
                settings = json.loads(coconut.read_text())
            except (OSError, ValueError):
                settings = {}
            if isinstance(settings, dict) and settings.get("latent_steps") == 1 and settings.get("requires_custom_inference") is True:
                ident = "coconut/" + path.relative_to(directory).as_posix()
                device = "mps" if platform.system() == "Darwin" and platform.machine() == "arm64" else "cuda" if native_backend == "cuda" else "cpu"
                library[ident] = Model(ident, checkpoint_name(path, directory), "coconut-" + device, path)
            continue
        if model_type in {"recurrent_gemma", "zamba2", "xlstm", "blt", "ttt", "based", "retnet",
                          "hgrn2", "yoco", "stripedhyena", "megalodon", "ouro"} and any(
                (path / fn).is_file() for fn in ("model.safetensors", "model.safetensors.index.json",
                                               "pytorch_model.bin", "pytorch_model.bin.index.json")):
            ident = "reference/" + path.relative_to(directory).as_posix()
            backend = "torch-cuda" if native_backend == "cuda" else "torch-cpu"
            library[ident] = Model(ident, checkpoint_name(path, directory), backend, path)
    # Include ordinary HF checkpoints and report artifacts that cannot be loaded.
    from .model_discovery import complete_weights, checkpoint_reason, causal_model_types
    represented = {model.path for model in library.values()}
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    for config in sorted(directory.rglob("config.json")):
        path = config.parent
        if any(part.startswith(".") for part in path.relative_to(directory).parts):
            continue
        reason = None
        try:
            data = json.loads(config.read_text())
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
        except (OSError, ValueError) as error:
            data, reason = {}, f"Invalid config.json: {error}"
        reason = reason or complete_weights(path, allow_unindexed="mlx/" + path.relative_to(directory).as_posix() in library)
        custom = (path / "coconut_config.json").is_file()
        littlebit = (path / "littlebit_config.json").is_file() or data.get("quant_mod") == "LittleBitLinear"
        quant = data.get("quantization")
        mlx = hub_manifest(path, directory).get("format") == "mlx" or (
            isinstance(quant, dict) and "bits" in quant and "group_size" in quant)
        if path in represented:
            if reason:
                for ident, model in list(library.items()):
                    if model.path == path:
                        library[ident] = Model(model.id, model.name, model.backend, path, model.ssd, False, reason)
            continue
        if custom:
            reason = reason or "This custom Coconut checkpoint needs a compatible feedback adapter and coconut_gemma.py."
        elif mlx or littlebit:
            reason = reason or "This checkpoint requires the Apple Silicon MLX backend. Install MLX or use a compatible GGUF export."
        else:
            reason = reason or checkpoint_reason(data, causal_model_types())
            if not reason and not any((path / name).is_file() for name in (
                    "model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")):
                reason = "Transformers needs standard HF weights or a shard index. Export this checkpoint to safetensors or GGUF."
        ident = "transformers/" + path.relative_to(directory).as_posix()
        device = "cuda" if native_backend == "cuda" else "mps" if apple and native_backend == "metal" else "cpu"
        library[ident] = Model(ident, checkpoint_name(path, directory), "hf-" + device, path,
                               available=reason is None, reason=reason)
    for ident, model in list(library.items()):
        if model.id.startswith("gguf/"):
            match = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", model.path.name)
            if match:
                total = int(match[2])
                stem = model.path.name[:match.start()]
                reason = None if 0 < total <= 99999 and all(
                    model.path.with_name(f"{stem}-{i:05d}-of-{total:05d}.gguf").is_file()
                    for i in range(1, total + 1)) else "GGUF shard set is incomplete. Copy or download all shards."
                if reason:
                    library[ident] = Model(model.id, model.name, model.backend, model.path, model.ssd, False, reason)
    represented = {model.path for model in library.values()}
    for weights in sorted(directory.rglob("model.safetensors")):
        path = weights.parent
        if path not in represented and not (path / "config.json").exists() and not any(
                part.startswith(".") for part in path.relative_to(directory).parts):
            ident = "transformers/" + path.relative_to(directory).as_posix()
            library[ident] = Model(ident, checkpoint_name(path, directory), "unavailable", path,
                                   available=False, reason="Missing config.json. Copy the model configuration and tokenizer files alongside the weights.")
    for ident, model in list(library.items()):
        library[ident] = Model(
            model.id, model.name, model.backend, model.path, model.ssd,
            model.available, model.reason, native_context_length(model.path),
        )
    return library


def resident_bytes(pid):
    try:
        if sys.platform.startswith("linux"):
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        value = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], timeout=2, stderr=subprocess.DEVNULL)
        return int(value.strip()) * 1024
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


def resident_tree_bytes(pid):
    """InferSSD's Python launcher and its native child share one worker lifetime."""
    try:
        output = subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss="], timeout=2, stderr=subprocess.DEVNULL)
        rows = [tuple(map(int, line.split())) for line in output.splitlines() if len(line.split()) == 3]
        selected = {pid}
        while True:
            children = {child for child, parent, rss in rows if parent in selected}
            expanded = selected | children
            if expanded == selected:
                break
            selected = expanded
        values = [rss * 1024 for child, parent, rss in rows if child in selected]
        return sum(values) if values else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class Worker:
    def __init__(self, model, ctx, use_ssd=False, ram_budget_gb=None, load_options=None):
        self.model = model
        self.ctx = ctx
        self.load_options = dict(load_options or {})
        self.use_ssd, self.ram_budget_gb = use_ssd, ram_budget_gb
        self.model_bytes = None
        self.state = "loading"
        self.diagnostics = deque(maxlen=8)
        with socket.socket() as port:
            port.bind(("127.0.0.1", 0))
            self.port = port.getsockname()[1]
        addr = ["--host", "127.0.0.1", "--port", str(self.port)]
        if use_ssd:
            from .ssd import command_for_model
            command = command_for_model(model.path, host="127.0.0.1", port=self.port,
                                        budget_gb=ram_budget_gb, ctx=ctx, backend=model.backend)
        elif model.backend == "mlx":
            command = [sys.executable, str(ROOT / "littlebit_runtime/cli.py"), "mlx-server",
                       "--model", str(model.path), "--ctx-size", str(ctx)]
            step = self.load_options.get("ubatch_size") or self.load_options.get("batch_size")
            if step is not None:
                command += ["--prefill-step-size", str(step)]
            if self.load_options.get("kv_bits") is not None:
                command += ["--kv-bits", str(self.load_options["kv_bits"])]
            command += addr
        elif model.backend.startswith("torch-"):
            command = [sys.executable, str(ROOT / "littlebit_runtime/cli.py"), "reference-server", "--model", str(model.path),
                       "--device", model.backend.removeprefix("torch-"), "--alias", model.id, "--ctx-size", str(ctx), *addr]
        elif model.backend.startswith("hf-"):
            command = [sys.executable, str(ROOT / "littlebit_runtime/cli.py"), "reference-server", "--model", str(model.path),
                       "--architecture", "transformers", "--device", model.backend.removeprefix("hf-"),
                       "--alias", model.id, "--ctx-size", str(ctx), *addr]
        elif model.backend.startswith("coconut-"):
            command = [sys.executable, "-m", "littlebit_runtime.coconut_server", "--model", str(model.path),
                       "--device", model.backend.removeprefix("coconut-"), "--alias", model.id, "--ctx-size", str(ctx), *addr]
        else:
            from .cli import native_binary
            binary = native_binary(model.backend, "llama-server", root=ROOT)
            if not binary.is_file():
                raise ValueError(f"Build the {model.backend} backend with bin/lmengine build --backend {model.backend}")
            ngl = "0" if model.backend == "cpu" else str(self.load_options.get("gpu_layers", "auto"))
            command = [str(binary), "-m", str(model.path), "--alias", model.id, "-c", str(ctx),
                       "--parallel", "1", "-ngl", ngl]
            if self.load_options.get("threads") is not None:
                command += ["-t", str(self.load_options["threads"])]
            if self.load_options.get("batch_size") is not None:
                command += ["-b", str(self.load_options["batch_size"])]
            if self.load_options.get("ubatch_size") is not None:
                command += ["-ub", str(self.load_options["ubatch_size"])]
            if self.load_options.get("flash_attn") is not None:
                command += ["-fa", str(self.load_options["flash_attn"])]
            if "kv_offload" in self.load_options:
                command.append("-kvo" if self.load_options["kv_offload"] else "-nkvo")
            if self.load_options.get("cache_type_k") is not None:
                command += ["-ctk", str(self.load_options["cache_type_k"])]
            if self.load_options.get("cache_type_v") is not None:
                command += ["-ctv", str(self.load_options["cache_type_v"])]
            if self.load_options.get("load_mode") is not None:
                command += ["-lm", str(self.load_options["load_mode"])]
            if self.load_options.get("rope_freq_base") is not None:
                command += ["--rope-freq-base", str(self.load_options["rope_freq_base"])]
            if self.load_options.get("rope_freq_scale") is not None:
                command += ["--rope-freq-scale", str(self.load_options["rope_freq_scale"])]
            if "ctx_shift" in self.load_options:
                command.append("--context-shift" if self.load_options["ctx_shift"] else "--no-context-shift")
            command += addr
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        env={**os.environ, "LITTLEBIT_REPORT_MEMORY": "1", "NO_COLOR": "1"},
                                        text=True, errors="replace", start_new_session=True)
        threading.Thread(target=self._read_logs, daemon=True).start()

    def _read_logs(self):
        with self.process.stdout as stream:
            for line in stream:
                self.diagnostics.append(line.rstrip())
                reported = re.search(r"littlebit_model_bytes=(\d+)", line)
                if reported:
                    self.model_bytes = int(reported[1])

    def ready(self, cancelled=None):
        deadline = time.monotonic() + (900 if self.use_ssd or self.model.backend.startswith("coconut-") else 180)
        while time.monotonic() < deadline:
            if cancelled is not None and cancelled():
                raise ValueError("Request cancelled while loading the model")
            if self.process.poll() is not None:
                raise ValueError(f"{self.model.name} exited during load. " + " ".join(list(self.diagnostics)[-4:]))
            conn = HTTPConnection("127.0.0.1", self.port, timeout=2)
            try:
                conn.request("GET", "/v1/models" if self.model.backend == "mlx" else "/health")
                if conn.getresponse().status == 200 and (self.model.backend != "mlx" or self.model_bytes is not None):
                    self.state = "ready"
                    return
            except OSError:
                pass
            finally:
                conn.close()
            time.sleep(0.15)
        raise ValueError(f"Timed out loading {self.model.name}")

    def stop(self):
        if self.process.poll() is None:
            # InferSSD's launcher releases its guardian lease on SIGTERM.
            self.process.terminate()
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                if self.use_ssd:
                    try:
                        os.killpg(self.process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    self.process.kill()
                self.process.wait()


class Engine:
    def __init__(self, directory, backend, ctx):
        self.directory, self.native_backend = Path(directory).resolve(), backend
        self.library = discover(directory, backend)
        self.ctx = ctx
        self.settings = SettingsStore(self.directory)
        self.worker = None
        self.lock = threading.Lock()
        self.closing = threading.Event()
        self.hub = None
        self._hub_lock = threading.Lock()
        self._library_lock = threading.Lock()
        self._scan_lock = threading.Lock()
        self._last_scan = time.monotonic()
        self.local_api = None
        self._api_lock = threading.Lock()

    def get_local_api(self):
        with self._api_lock:
            if self.closing.is_set():
                raise ValueError("LMengine is stopping")
            if self.local_api is None:
                from .local_server import LocalServer
                self.local_api = LocalServer(self)
            return self.local_api

    def get_hub(self):
        with self._hub_lock:
            if self.closing.is_set():
                raise ValueError("LMengine is stopping")
            if self.hub is None:
                from .hub import HubService
                self.hub = HubService(self.directory, on_complete=self.refresh_library)
            return self.hub

    def refresh_if_due(self):
        if time.monotonic() - self._last_scan < 5 or not self._scan_lock.acquire(blocking=False):
            return
        try:
            self.refresh_library()
            self._last_scan = time.monotonic()
        finally:
            self._scan_lock.release()

    def refresh_library(self, *_):
        if self.closing.is_set():
            return
        fresh = discover(self.directory, self.native_backend)
        with self._library_lock:
            if not self.closing.is_set():
                self.library = fresh

    def select(self, model, use_ssd=False, ram_budget_gb=None, cancelled=None, load_options=None):
        if not model.available:
            raise ValueError(model.reason or "This checkpoint is unavailable")
        if self.closing.is_set():
            raise ValueError("The local chat server is stopping")
        if cancelled is not None and cancelled():
            raise ValueError("Request cancelled while loading the model")
        effective_ctx, _, _, extra_load = split_load_options(load_options, self.ctx)
        existing = self.worker
        if existing and existing.model == model and existing.process.poll() is None:
            existing_ctx = existing.ctx if isinstance(getattr(existing, "ctx", None), int) else self.ctx
            existing_load = existing.load_options if isinstance(getattr(existing, "load_options", None), dict) else {}
            if (existing.use_ssd == use_ssd and existing.ram_budget_gb == ram_budget_gb and
                    existing_ctx == effective_ctx and existing_load == extra_load):
                return existing
        self.stop()
        if extra_load:
            worker = self.worker = Worker(model, effective_ctx, use_ssd=use_ssd,
                                          ram_budget_gb=ram_budget_gb, load_options=extra_load)
        else:
            worker = self.worker = Worker(model, effective_ctx, use_ssd=use_ssd,
                                          ram_budget_gb=ram_budget_gb)
        try:
            if self.closing.is_set():
                raise ValueError("The local chat server is stopping")
            worker.ready(cancelled=cancelled)
        except Exception:
            worker.stop()
            worker.state = "error"
            raise
        return worker

    def stop(self):
        if self.worker:
            self.worker.stop()
            self.worker = None

    def shutdown(self):
        self.closing.set()
        with self._api_lock:
            if self.local_api is not None:
                self.local_api.stop()
        with self._hub_lock:
            if self.hub is not None:
                self.hub.close()
        self.stop()  # Interrupt a request waiting for the worker to become ready.
        with self.lock:
            self.stop()  # Catch a worker launched during the first stop.

    def status(self):
        self.refresh_if_due()
        worker = self.worker
        alive = worker is not None and worker.process.poll() is None
        state = worker.state if alive else ("error" if worker else "idle")
        if alive and worker.model.backend == "mlx" and worker.model_bytes is None:
            state = "loading"
        try:
            from .ssd import available
            ssd_available = available(next((m.backend for m in self.library.values() if m.id.startswith("gguf/")), "auto"))
        except (ImportError, OSError, ValueError):
            ssd_available = False
        active_ctx = worker.ctx if alive and isinstance(getattr(worker, "ctx", None), int) else (self.ctx if alive else None)
        active_load = dict(worker.load_options) if alive and isinstance(getattr(worker, "load_options", None), dict) else {}
        return {"models": [m.describe() for m in self.library.values()],
                "active": worker.model.id if worker else None,
                "status": state,
                "default_ctx": self.ctx,
                "active_ctx": active_ctx,
                "active_load_options": active_load,
                "model_bytes": worker.model_bytes if alive else None,
                "rss_bytes": resident_tree_bytes(worker.process.pid) if alive and getattr(worker, "use_ssd", False) else
                             resident_bytes(worker.process.pid) if alive else None,
                "ssd_available": ssd_available,
                "ssd_active": bool(alive and getattr(worker, "use_ssd", False)),
                "ram_budget_gb": getattr(worker, "ram_budget_gb", None) if alive else None}


class Handler(BaseHTTPRequestHandler):
    def server_request(self, action=None, body=None):
        from .local_server import ServerError
        try:
            service = self.server.engine.get_local_api()
            if action is None:
                return self.reply(200, service.status())
            if not isinstance(body, dict):
                raise ValueError("Expected a server control request")
            if action == "start":
                service.start(body.get("port", 1234))
            elif action == "stop":
                service.stop()
            elif action == "load":
                service.load(
                    body.get("model"),
                    body.get("use_ssd") if "use_ssd" in body else None,
                    body.get("ram_budget_gb") if "ram_budget_gb" in body else None,
                    params=body.get("params"),
                )
            elif action == "unload":
                service.unload()
            else:
                return self.reply(404, {"error": {"message": "Unknown server control"}})
            self.reply(202 if action == "load" else 200, service.status())
        except ServerError as error:
            self.reply(error.status_code, {"error": {"message": str(error)}})
        except (ValueError, TypeError) as error:
            self.reply(400, {"error": {"message": str(error)}})

    def hub_request(self, path, query=None, body=None):
        from .hub import HubError
        try:
            hub = self.server.engine.get_hub()
            if query is not None:
                values = parse_qs(query, keep_blank_values=True, max_num_fields=8)
                if any(len(items) != 1 for items in values.values()):
                    raise ValueError("Query parameters must not be repeated")
                params = {key: items[0] for key, items in values.items()}
                if path == "/api/hub/search":
                    result = hub.search(params.get("q", ""), format=params.get("format", "gguf"))
                elif path == "/api/hub/repository":
                    result = hub.repository(params.get("repo_id"), revision=params.get("revision") or None)
                elif path == "/api/hub/downloads":
                    result = {"jobs": hub.jobs()}
                else:
                    return self.reply(404, {"error": {"message": "Unknown Hub endpoint"}})
                return self.reply(200, result)
            if not isinstance(body, dict):
                raise ValueError("Expected a model download request")
            if path == "/api/hub/download":
                result = hub.start(body.get("repo_id"), body.get("revision"), body.get("variant_ids"))
                return self.reply(202, {"job": result})
            if path == "/api/hub/cancel":
                ident = body.get("job_id")
                if not isinstance(ident, str) or not ident or len(ident) > 100:
                    raise ValueError("Expected a download job ID")
                return self.reply(200, {"cancelled": hub.cancel(ident)})
            self.reply(404, {"error": {"message": "Unknown Hub endpoint"}})
        except HubError as error:
            self.reply(error.status_code, {"error": {"message": str(error)}})
        except (ValueError, TypeError) as error:
            self.reply(400, {"error": {"message": str(error)}})
        except Exception as error:
            # Hub errors may include token-bearing redirect URLs. Keep those local.
            code = getattr(getattr(error, "response", None), "status_code", None)
            status = code if code in (401, 403, 404, 429) else 502
            message = {401: "Sign in locally with hf auth login to access this repository.",
                       403: "Access restricted. Review the model terms on Hugging Face and sign in locally.",
                       404: "Hugging Face repository or revision not found.",
                       429: "Hugging Face rate limit reached. Try again shortly."}.get(status,
                       "Could not reach Hugging Face. Check the connection and try again.")
            self.reply(status, {"error": {"message": message}})

    def disconnected(self):
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable and not self.connection.recv(1, socket.MSG_PEEK))
        except (OSError, ValueError):
            return True

    def stream_error(self, message):
        try:
            self.wfile.write(b"data: " + json.dumps({"error": {"message": message}}).encode() + b"\n\n")
            self.wfile.flush()
        except OSError:
            pass

    def watch_disconnect(self, upstream, done):
        while not done.is_set():
            try:
                readable, _, _ = select.select([self.connection], [], [], 0.2)
                if readable and not self.connection.recv(1, socket.MSG_PEEK):
                    upstream.shutdown(socket.SHUT_RDWR)
                    return
                if readable:
                    done.wait(0.2)
            except (OSError, ValueError):
                return

    def reply(self, status, data, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def loopback(self):
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if host.split(":")[0] not in ("localhost", "127.0.0.1") or (origin and origin != "http://" + host):
            self.reply(403, {"error": {"message": "This workspace accepts local, same-origin requests."}})
            return False
        return True

    def _read_json_body(self, max_bytes=65536, label="request"):
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= max_bytes:
            raise OverflowError(f"{label} must fit within {max_bytes // 1024} KiB")
        return json.loads(self.rfile.read(size), parse_constant=reject_json_constant)

    def settings_request(self, body):
        engine = self.server.engine
        try:
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            action = body.get("action", "set")
            scope = body.get("scope", "chat")
            model_id = body.get("model")
            if not isinstance(model_id, str) or not model_id:
                raise ValueError("model must be a non-empty string")
            if action == "reset":
                saved = engine.settings.reset_model_params(scope, model_id)
            elif action == "set":
                if model_id not in engine.library:
                    raise ValueError("Select an available local model")
                if "params" in body and body["params"] is not None:
                    if not isinstance(body["params"], dict):
                        raise ValueError("params must be a JSON object")
                    raw_params = body["params"]
                else:
                    raw_params = {}
                if raw_params.get("use_ssd") is True:
                    if not (engine.library[model_id].ssd or {}).get("eligibleMoE"):
                        raise ValueError("InferSSD requires a supported routed-expert MoE GGUF; this model is ineligible")
                saved = engine.settings.set_model_params(
                    scope, model_id, raw_params, replace=bool(body.get("replace", False))
                )
            else:
                raise ValueError("Unknown settings action")
            if body.get("apply") is True and scope == "chat" and model_id in engine.library:
                model = engine.library[model_id]
                if not engine.lock.acquire(blocking=False):
                    return self.reply(409, {"error": {"message": "Another reply is in progress. Reload when it finishes."}})
                try:
                    use_ssd = bool(saved.get("use_ssd", False))
                    ram_budget_gb = saved.get("ram_budget_gb") if use_ssd else None
                    load_opts = {k: v for k, v in saved.items() if k in LOAD_KEYS - {"use_ssd", "ram_budget_gb"}}
                    if load_opts:
                        engine.select(model, use_ssd=use_ssd, ram_budget_gb=ram_budget_gb, load_options=load_opts)
                    else:
                        engine.select(model, use_ssd=use_ssd, ram_budget_gb=ram_budget_gb)
                finally:
                    engine.lock.release()
            return self.reply(200, {
                "scope": scope, "model": model_id, "params": saved,
                "settings": engine.settings.snapshot(),
            })
        except (ValueError, TypeError) as error:
            return self.reply(400, {"error": {"message": str(error)}})

    def presets_request(self, path, body):
        engine = self.server.engine
        try:
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            if path == "/api/presets":
                if "params" in body and body["params"] is not None:
                    if not isinstance(body["params"], dict):
                        raise ValueError("params must be a JSON object")
                    raw_params = body["params"]
                else:
                    raw_params = {}
                entry = engine.settings.save_preset(
                    body.get("name"), raw_params, preset_id=body.get("preset_id")
                )
                return self.reply(200, {"preset": entry, "settings": engine.settings.snapshot()})
            if path == "/api/presets/apply":
                scope = body.get("scope", "chat")
                model_id = body.get("model")
                if not isinstance(model_id, str) or model_id not in engine.library:
                    raise ValueError("Select an available local model")
                preset_id = body.get("preset_id")
                preset = engine.settings.snapshot()["presets"].get(preset_id) if isinstance(preset_id, str) else None
                if preset and preset["params"].get("use_ssd") is True:
                    if not (engine.library[model_id].ssd or {}).get("eligibleMoE"):
                        raise ValueError("InferSSD requires a supported routed-expert MoE GGUF; this model is ineligible")
                applied = engine.settings.apply_preset(preset_id, scope, model_id)
                return self.reply(200, {
                    "scope": scope, "model": model_id, "params": applied,
                    "settings": engine.settings.snapshot(),
                })
            if path == "/api/presets/delete":
                removed = engine.settings.delete_preset(body.get("preset_id"))
                return self.reply(200, {"deleted": removed["id"], "settings": engine.settings.snapshot()})
            return self.reply(404, {"error": {"message": "Unknown preset endpoint"}})
        except KeyError as error:
            return self.reply(404, {"error": {"message": error.args[0]}})
        except (ValueError, TypeError) as error:
            return self.reply(400, {"error": {"message": str(error)}})

    def do_GET(self):
        if not self.loopback():
            return
        route = urlsplit(self.path)
        path = route.path
        if path == "/api/models":
            self.reply(200, self.server.engine.status())
        elif path == "/api/settings":
            self.reply(200, self.server.engine.settings.snapshot())
        elif path == "/api/server":
            self.server_request()
        elif path.startswith("/api/hub/"):
            self.hub_request(path, query=route.query)
        elif path in ASSETS:
            name, mime = ASSETS[path]
            self.reply(200, (ROOT / "web" / name).read_bytes(), mime)
        elif path == "/favicon.ico":
            self.reply(204, b"")
        else:
            self.reply(404, {"error": {"message": "Unknown path"}})

    def do_POST(self):
        if not self.loopback():
            return
        if self.path in ("/api/hub/download", "/api/hub/cancel", "/api/settings",
                         "/api/presets", "/api/presets/apply", "/api/presets/delete") or self.path.startswith("/api/server/"):
            try:
                body = self._read_json_body(65536, "Control request")
            except OverflowError as error:
                return self.reply(413, {"error": {"message": str(error)}})
            except (ValueError, TypeError):
                return self.reply(400, {"error": {"message": "Expected a valid JSON request"}})
            if self.path == "/api/settings":
                return self.settings_request(body)
            if self.path == "/api/presets" or self.path.startswith("/api/presets/"):
                return self.presets_request(self.path, body)
            if self.path.startswith("/api/server/"):
                return self.server_request(self.path.removeprefix("/api/server/"), body)
            return self.hub_request(self.path, body=body)
        if self.path != "/v1/chat/completions":
            return self.reply(404, {"error": {"message": "Unknown path"}})
        try:
            body = self._read_json_body(4 * 1024 * 1024, "Chat")
        except OverflowError as error:
            return self.reply(413, {"error": {"message": str(error)}})
        except (ValueError, TypeError) as error:
            return self.reply(400, {"error": {"message": str(error)}})
        return self.chat_request(body)

    def native_trace(self, worker, event, *, streamed=False):
        verbose = event.pop("__verbose", None)
        if isinstance(verbose, dict) and "prompt" in verbose:
            tokens = verbose.get("tokens", [])
            completion_tokens = ((event.get("usage") or {}).get("completion_tokens")) or 0
            if not tokens and streamed and getattr(worker, "use_ssd", False) and completion_tokens > 0:
                event["raw"] = {
                    "prompt": verbose["prompt"],
                    "response": None,
                    "response_token_ids": [],
                    "protocol": "llama-server-ssd-stream-unpatched",
                    "note": "Streamed InferSSD mode does not expose generated token IDs; disable SSD offload or use non-streamed mode for full raw tokens.",
                }
                return event
            conn = HTTPConnection("127.0.0.1", worker.port, timeout=30)
            try:
                conn.request("POST", "/detokenize", json.dumps({"tokens": tokens}), {"Content-Type": "application/json"})
                result = conn.getresponse()
                data = json.loads(result.read())
                if result.status != 200:
                    raise ValueError("Could not decode raw generation tokens")
                event["raw"] = {"prompt": verbose["prompt"], "response": data["content"],
                                "response_token_ids": tokens}
            finally:
                conn.close()
        return event

    def _gguf_count_tokens(self, worker, candidate_messages, chat_template_kwargs=None):
        tpl_body = {"messages": candidate_messages}
        if chat_template_kwargs:
            tpl_body["chat_template_kwargs"] = chat_template_kwargs
        conn = HTTPConnection("127.0.0.1", worker.port, timeout=30)
        try:
            conn.request("POST", "/apply-template", json.dumps(tpl_body), {"Content-Type": "application/json"})
            res = conn.getresponse()
            raw = res.read()
            if res.status != HTTPStatus.OK:
                detail = None
                try:
                    parsed = json.loads(raw)
                    err = parsed.get("error")
                    detail = err.get("message") if isinstance(err, dict) else err
                except (ValueError, AttributeError):
                    pass
                raise ClientInputError(str(detail or "Failed to apply chat template"))
            rendered = json.loads(raw).get("prompt", "")
            tok_body = {"content": rendered, "add_special": True, "parse_special": True}
            conn.request("POST", "/tokenize", json.dumps(tok_body), {"Content-Type": "application/json"})
            tok_res = conn.getresponse()
            tok_raw = tok_res.read()
            if tok_res.status != HTTPStatus.OK:
                raise ValueError("Failed to tokenize formatted prompt")
            return len(json.loads(tok_raw).get("tokens", []))
        finally:
            conn.close()

    def chat_request(self, body):
        engine = self.server.engine
        scope = getattr(self, "_settings_scope", "chat")
        try:
            if not isinstance(body, dict):
                raise ValueError("Expected a chat request")
            model = engine.library.get(body.get("model"))
            if model is None:
                raise ValueError("Select an available local model")
            if not model.available:
                raise ValueError(model.reason or "This checkpoint is unavailable")
            settings_store = getattr(engine, "settings", None)
            saved = settings_store.get_model_params("chat", model.id) if (scope == "chat" and settings_store) else {}
            use_ssd = body["use_ssd"] if "use_ssd" in body and body["use_ssd"] is not None else bool(saved.get("use_ssd", False))
            if type(use_ssd) is not bool:
                raise ValueError("use_ssd must be a boolean")
            if use_ssd and not (model.ssd or {}).get("eligibleMoE"):
                raise ValueError("InferSSD requires a supported routed-expert MoE GGUF; this model is ineligible")
            raw_budget = body.get("ram_budget_gb") if "ram_budget_gb" in body else saved.get("ram_budget_gb")
            ram_budget_gb = raw_budget if use_ssd else None
            if ram_budget_gb is not None and (type(ram_budget_gb) not in (int, float) or
                    not math.isfinite(ram_budget_gb) or not 2 <= ram_budget_gb <= 1024):
                raise ValueError("ram_budget_gb must be between 2 and 1024 GiB")
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) and
                    m.get("role") in ("user", "assistant", "system") and isinstance(m.get("content"), str) for m in messages):
                raise ValueError("Expected text chat messages")
            if "include_raw" in body and type(body["include_raw"]) is not bool:
                raise ValueError("include_raw must be a boolean")
            if "stream" in body and not isinstance(body["stream"], bool):
                raise ValueError("stream must be a boolean")
            if "stream_options" in body and (not isinstance(body["stream_options"], dict) or
                    any(key != "include_usage" for key in body["stream_options"]) or
                    not isinstance(body["stream_options"].get("include_usage"), bool)):
                raise ValueError("stream_options must contain a boolean include_usage")
            merged_params = merge_chat_and_request(saved, body)
        except (ValueError, TypeError) as error:
            return self.reply(400, {"error": {"message": str(error)}})
        if not engine.lock.acquire(blocking=False):
            return self.reply(409, {"error": {"message": "Another reply is in progress. Try again when it finishes."}})

        conn = None
        response = None
        started = False
        done = threading.Event()
        try:
            _, _, _, extra_load = split_load_options(merged_params, engine.ctx)
            select_load = {}
            if "context_length" in merged_params:
                select_load["context_length"] = merged_params["context_length"]
            select_load.update(extra_load)
            if select_load:
                worker = engine.select(model, use_ssd=use_ssd, ram_budget_gb=ram_budget_gb,
                                       cancelled=self.disconnected, load_options=select_load)
            else:
                worker = engine.select(model, use_ssd=use_ssd, ram_budget_gb=ram_budget_gb, cancelled=self.disconnected)
            effective_ctx = merged_params.get("context_length") or (
                worker.ctx if isinstance(getattr(worker, "ctx", None), int) else engine.ctx
            )
            messages = [{"role": m["role"], "content": m["content"]} for m in messages]
            max_input = merged_params.get("max_input_tokens")
            overflow = merged_params.get("overflow_policy", "error")
            prompt_tokens = None
            if model.id.startswith("gguf/") and (max_input is not None or overflow == "truncate"):
                if overflow == "truncate":
                    if max_input is not None:
                        limit = min(max_input, max(1, effective_ctx - 1))
                    else:
                        reserve = merged_params.get("max_tokens", 512)
                        if reserve < 1 or reserve >= effective_ctx:
                            reserve = max(1, min(512, effective_ctx // 4))
                        limit = max(1, effective_ctx - min(reserve, max(1, effective_ctx - 1)))
                    chat_kwargs = {"enable_thinking": bool(merged_params["enable_thinking"])} if "enable_thinking" in merged_params else None
                    try:
                        messages, _, prompt_tokens = truncate_messages(
                            messages,
                            lambda msgs: self._gguf_count_tokens(worker, msgs, chat_kwargs),
                            limit,
                        )
                    except ClientInputError:
                        raise
                    except ValueError as err:
                        raise ClientInputError(str(err)) from err
                else:
                    chat_kwargs = {"enable_thinking": bool(merged_params["enable_thinking"])} if "enable_thinking" in merged_params else None
                    prompt_tokens = self._gguf_count_tokens(worker, messages, chat_kwargs)
                    if prompt_tokens > max_input:
                        raise ClientInputError(
                            f"Prompt uses {prompt_tokens} tokens, exceeding max_input_tokens ({max_input}). "
                            f"Shorten the prompt or switch overflow_policy to 'truncate'."
                        )

            backend_kind = ("mlx" if model.backend == "mlx"
                            else "torch" if model.backend.startswith("torch-")
                            else "hf" if model.backend.startswith("hf-")
                            else "coconut" if model.backend.startswith("coconut-")
                            else "gguf")
            payload = {k: body[k] for k in ("stream", "stream_options", "include_raw") if k in body}
            payload.update(translate_generation_payload(
                merged_params, backend=backend_kind, context_length=effective_ctx, prompt_tokens=prompt_tokens,
            ))
            if backend_kind != "gguf":
                if max_input is not None:
                    payload["max_input_tokens"] = max_input
                if "overflow_policy" in merged_params:
                    payload["overflow_policy"] = overflow
            payload.update(model=str(model.path) if model.backend == "mlx" else model.path.name if use_ssd else model.id,
                           messages=messages)
            if model.backend != "mlx":
                payload["timings_per_token"] = True
            native_trace = body.get("include_raw") and model.id.startswith("gguf/")
            if native_trace:
                payload.update(verbose=True, return_tokens=True)
            conn = HTTPConnection("127.0.0.1", worker.port, timeout=300)
            conn.request("POST", self.path, json.dumps(payload), {"Content-Type": "application/json"})
            if payload.get("stream") and conn.sock is not None:
                threading.Thread(target=self.watch_disconnect, args=(conn.sock, done), daemon=True).start()
            response = conn.getresponse()
            if response.status != HTTPStatus.OK or not payload.get("stream"):
                data = response.read()
                if response.status == HTTPStatus.OK and native_trace:
                    data = self.native_trace(worker, json.loads(data), streamed=False)
                return self.reply(response.status, data, "application/json")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            started = True
            completed = False
            for line in response:
                if native_trace and line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                    event = self.native_trace(worker, json.loads(line[5:]), streamed=True)
                    line = b"data: " + json.dumps(event).encode() + b"\n"
                self.wfile.write(line)
                self.wfile.flush()
                if line.startswith(b"data:") and line[5:].strip() == b"[DONE]":
                    completed = True
            if not completed:
                self.stream_error("The model stream ended before completion")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except ClientInputError as error:
            if not started:
                self.reply(400, {"error": {"message": str(error)}})
        except (ValueError, OSError, TimeoutError, HTTPException) as error:
            if self.disconnected():
                return
            if started:
                self.stream_error(str(error))
            else:
                self.reply(502, {"error": {"message": str(error)}})
        finally:
            done.set()
            if response:
                response.close()
            if conn:
                conn.close()
            engine.lock.release()


def main(argv):
    from littlebit_runtime.cli import native_default
    parser = argparse.ArgumentParser(prog="LMengine web", description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--backend", choices=("cpu", "metal", "cuda"), default=native_default(), help="GGUF inference backend")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ctx-size", type=int, default=4096, help="native context length")
    args = parser.parse_args(argv)
    if not args.models_dir.is_dir() or args.ctx_size < 1:
        parser.error("Supply an existing models directory and a positive context length")
    engine = Engine(args.models_dir.resolve(), args.backend, args.ctx_size)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.engine = engine
        print(f"LMengine: http://127.0.0.1:{server.server_port} ({len(engine.library)} models)", flush=True)
        def terminate(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, terminate)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, terminate)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            engine.shutdown()
