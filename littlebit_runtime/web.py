"""Loopback chat gateway for local GGUF and MLX models."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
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

from . import apple, attachments, betelgeuse, chat_format, modes, runtime_core, packing, tool_calls, variants, vision
from .folders import ModelFolders
from .scheduler import Scheduler, SchedulingError
from .residency import LoadConflict, WorkerPool
from .request_log import RequestLog
from .parameters import (
    compact_params,
    editor_params,
    LOAD_KEYS,
    SettingsStore,
    merge_chat_and_request,
    native_context_length,
    translate_generation_payload,
    truncate_messages,
)

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/logo.svg": ("logo.svg", "image/svg+xml"),
          "/markdown.js": ("markdown.js", "text/javascript"),
          "/style.css": ("style.css", "text/css"), "/hub.js": ("hub.js", "text/javascript"),
          "/hub.css": ("hub.css", "text/css"), "/server.js": ("server.js", "text/javascript"),
          "/server.css": ("server.css", "text/css"), "/params.js": ("params.js", "text/javascript"),
          "/params.css": ("params.css", "text/css"), "/runtime.js": ("runtime.js", "text/javascript"),
          "/runtime.css": ("runtime.css", "text/css"),
          "/attachments.js": ("attachments.js", "text/javascript")}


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
    architecture: str | None = None
    littlebit: bool = False
    source_id: str | None = None
    variant_mode: str | None = None
    overlay: Path | None = None
    trained_passes: int | None = None
    littlebit_percent: int | None = None
    retrained: Path | None = None
    epochs: int = 0

    def describe(self):
        from .retrain import unavailable
        reason = modes.unsupported_reason(self)
        profiles = ["off"]
        if self.backend == "mlx" and apple.supported(self):
            profiles.extend(apple.PROFILES)
        elif self.available and self.id.startswith("gguf/") and self.variant_mode in (None, "off"):
            profiles.extend(["memory", "prefill", "repeat"])
            if apple.supported(self) or not betelgeuse.unavailable(self):
                profiles.append("basinkv")
        ssd = {k:v for k,v in self.ssd.items() if k != "path"} if self.ssd else self.ssd
        return {"id": self.id, "name": self.name, "backend": self.backend, "ssd": ssd,
                "architecture":self.architecture, "modes":["off"] if reason else list(modes.MODES),
                "mode_reason":reason, "littlebit":self.littlebit, "packing":packing.describe(self),
                "optimizations": profiles, "features": variants.features(self), "vision": vision.available(self),
                "chat_format": chat_format.display_profile(self),
                "variant_mode": self.variant_mode, "source_id": self.source_id,
                "littlebit_percent": self.littlebit_percent,
                "retrain_reason": unavailable(self), "epochs": self.epochs,
                "trained_passes": self.trained_passes, "base_name":variants.base_name(self),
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
            except (OSError, ValueError, RecursionError):
                pass
        parent = parent.parent
    return {}


def checkpoint_name(path, directory):
    provenance = hub_manifest(path, directory)
    name = provenance.get("repo_id") or path.name
    quant = provenance.get("quantization")
    return str(name) + (f" · {quant}" if quant else "")


@lru_cache(maxsize=256)
def _gguf_info(path, inode, size, mtime_ns):
    # Fingerprint the file rather than keeping a reader or a model-sized mmap open.
    try:
        from .ssd import metadata
        ssd = metadata(path)
    except (ValueError, OSError, ImportError, OverflowError):
        ssd = {"eligibleMoE": False, "reason": "SSD capability metadata is unavailable"}
    return ssd, ssd.get("context") or native_context_length(path)


def discover(directory, native_backend, *, external=False):
    """Classify candidates in a single walk. Never import code from a checkpoint."""
    from .model_discovery import complete_weights, checkpoint_reason, causal_model_types
    directory = Path(directory).resolve()
    if not directory.is_dir():
        return {}
    library = {}
    ggufs, configs, orphan_weights = runtime_core.scan(directory, link_files=not external)
    for relative, complete in runtime_core.gguf_sets(ggufs):
        path = directory / relative
        reason = None if complete else "GGUF shard set is incomplete. Copy or download all shards."
        try:
            stat = path.stat()
            ssd, context = _gguf_info(path, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        except OSError:
            continue
        provenance = hub_manifest(path, directory)
        name = f"{provenance['repo_id'].rsplit('/', 1)[-1]} · {path.stem}" if isinstance(provenance.get("repo_id"), str) else path.stem
        ident = "gguf/" + relative
        library[ident] = Model(ident, name, native_backend, path, ssd, not reason, reason, context,
                               ssd.get("architecture"), bool(ssd.get("littlebit")))

    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    has_mlx = apple and importlib.util.find_spec("mlx_lm")
    device = "cuda" if native_backend == "cuda" else "mps" if apple and native_backend == "metal" else "cpu"
    for relative in configs:
        config = directory / relative
        path = config.parent
        reason = None
        try:
            data = json.loads(config.read_text())
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
        except (OSError, ValueError, RecursionError) as error:
            data, reason = {}, f"Invalid config.json: {error}"
        kind = data.get("model_type")
        if not isinstance(kind, str):
            kind = None
        if "based.models." in json.dumps(data.get("mixer", {})):
            kind = "based"
        littlebit = (path / "littlebit_config.json").is_file() or data.get("quant_mod") == "LittleBitLinear"
        quant = data.get("quantization")
        mlx = data.get("lmengine_format") == "mlx" or hub_manifest(path, directory).get("format") == "mlx" or (
            isinstance(quant, dict) and "bits" in quant and "group_size" in quant)
        coconut = path / "coconut_config.json"
        prefix, backend = "transformers", "hf-" + device
        if external:
            try:
                if any(item.is_symlink() for item in path.iterdir() if not item.name.startswith(".")):
                    reason = "Additional checkpoints need local files without symbolic links."
            except OSError:
                continue
        reason = reason or complete_weights(path, allow_unindexed=bool(has_mlx and mlx), external=external)
        if not reason and not littlebit:
            littlebit = variants.has_factors(path)
        if coconut.is_file():
            if external:
                reason = "Checkpoints that execute custom code are disabled in additional folders."
            elif kind == "gemma4" and (path / "coconut_gemma.py").is_file() and (path / "model.safetensors").is_file():
                try:
                    settings = json.loads(coconut.read_text())
                except (OSError, ValueError, RecursionError):
                    settings = {}
                if isinstance(settings, dict) and settings.get("latent_steps") == 1 and settings.get("requires_custom_inference") is True:
                    prefix, backend = "coconut", "coconut-" + ("mps" if apple else device)
            if prefix != "coconut":
                reason = reason or "This custom Coconut checkpoint needs a compatible feedback adapter and coconut_gemma.py."
        elif kind in {"recurrent_gemma", "zamba2", "xlstm", "blt", "ttt", "based", "retnet",
                      "hgrn2", "yoco", "stripedhyena", "megalodon", "ouro"}:
            prefix = "reference"
            backend = "torch-cuda" if native_backend == "cuda" else "torch-cpu"
        elif mlx or littlebit:
            if has_mlx:
                prefix, backend = "mlx", "mlx"
                if kind in modes.QWEN4 and not importlib.util.find_spec("mlx_vlm"):
                    reason = reason or "Qwen4 needs MLX-VLM. Install requirements-mlx.txt."
            else:
                reason = reason or "This checkpoint requires the Apple Silicon MLX backend. Install MLX or use a compatible GGUF export."
        else:
            reason = reason or checkpoint_reason(data, causal_model_types())
            if not reason and not any((path / name).is_file() for name in (
                    "model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")):
                reason = "Transformers needs standard HF weights or a shard index. Export this checkpoint to safetensors or GGUF."
        ident = prefix + "/" + path.relative_to(directory).as_posix()
        library[ident] = Model(ident, checkpoint_name(path, directory), backend, path,
                               available=reason is None, reason=reason, architecture=kind, littlebit=littlebit,
                               trained_passes=data.get("total_ut_steps", 4) if kind == "ouro" and type(data.get("total_ut_steps", 4)) is int else None,
                               native_context=None if external and reason else native_context_length(path))
    for relative in orphan_weights:
        path = (directory / relative).parent
        if not (path / "config.json").exists():
            ident = "transformers/" + path.relative_to(directory).as_posix()
            library[ident] = Model(ident, checkpoint_name(path, directory), "unavailable", path,
                                   available=False, reason="Missing config.json. Copy the model configuration and tokenizer files alongside the weights.")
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
        if "optimization" in self.load_options:
            self.load_options["optimization"] = runtime_core.optimization_name(self.load_options["optimization"])
        self.plan = modes.validate_load(model, self.load_options, use_ssd)
        self.profile = self.load_options.get("optimization", "off")
        self.apple_worker = apple.handles(model, self.profile)
        self.vision_worker = vision.available(model) and self.profile == "off" and self.plan.mode == "off" and not use_ssd
        self.effective = {} if self.apple_worker else runtime_core.profile(
            self.profile, ctx, runtime_core.memory_mib() if self.profile != "off" else 0)
        self.effective.update(self.load_options)
        if self.profile != "off" and "ubatch_size" in self.effective and "ubatch_size" not in self.load_options:
            self.effective["ubatch_size"] = min(self.effective["ubatch_size"], self.effective.get("batch_size", ctx))
        self.use_ssd, self.ram_budget_gb = use_ssd, ram_budget_gb
        self.independent_contexts = model.backend == "mlx"
        self.parallel = 2 if self.independent_contexts else 1
        self.model_bytes = None
        self.context_bytes = self.compute_bytes = None
        self.state = "loading"
        self.load_progress = None
        self.diagnostics = deque(maxlen=8)
        with socket.socket() as port:
            port.bind(("127.0.0.1", 0))
            self.port = port.getsockname()[1]
        addr = ["--host", "127.0.0.1", "--port", str(self.port)]
        if use_ssd:
            from .ssd import command_for_model
            command = command_for_model(model.path, host="127.0.0.1", port=self.port,
                                        budget_gb=ram_budget_gb, ctx=ctx, backend=model.backend)
        elif self.apple_worker:
            command = apple.command(model, self.profile, ctx, self.port, self.load_options)
        elif self.vision_worker:
            self.parallel = 1
            self.independent_contexts = False
            command = [sys.executable, "-m", "littlebit_runtime.vision", "--model", str(model.path),
                       "--max-kv-size", str(ctx), "--max-num-seqs", "1", *addr]
            step = self.load_options.get("ubatch_size") or self.load_options.get("batch_size")
            if step:
                command += ["--prefill-step-size", str(step)]
            if self.load_options.get("kv_bits") is not None:
                command += ["--kv-bits", str(self.load_options["kv_bits"])]
        elif model.backend == "mlx" and (self.plan.mode != "off" or model.overlay or model.retrained or model.architecture in modes.QWEN4):
            command = [sys.executable, str(ROOT / "littlebit_runtime/cli.py"), "reference-server",
                       "--model", str(model.path), "--architecture", "mlx", "--alias", model.id,
                       "--ctx-size", str(ctx), *self.plan.args(), *addr,
                       "--prefill-step-size", str(self.effective.get("ubatch_size") or self.effective.get("batch_size") or 256)]
        elif model.backend == "mlx":
            command = [sys.executable, str(ROOT / "littlebit_runtime/cli.py"), "mlx-server",
                       "--model", str(model.path), "--ctx-size", str(ctx), "--prompt-cache-size", "0"]
            step = self.load_options.get("ubatch_size") or self.load_options.get("batch_size")
            if step is not None:
                command += ["--prefill-step-size", str(step)]
            if self.load_options.get("kv_bits") is not None:
                command += ["--kv-bits", str(self.load_options["kv_bits"])]
            command += addr
        elif model.backend.startswith("torch-"):
            command = [sys.executable, str(ROOT / "littlebit_runtime/cli.py"), "reference-server", "--model", str(model.path),
                       "--device", model.backend.removeprefix("torch-"), "--alias", model.id, "--ctx-size", str(ctx), *addr]
            if self.plan.mode != "off":
                command += self.plan.args()
        elif model.backend.startswith("hf-"):
            command = [sys.executable, str(ROOT / "littlebit_runtime/cli.py"), "reference-server", "--model", str(model.path),
                       "--architecture", "transformers", "--device", model.backend.removeprefix("hf-"),
                       "--alias", model.id, "--ctx-size", str(ctx), *addr]
            if self.plan.mode != "off":
                command += self.plan.args()
        elif model.backend.startswith("coconut-"):
            command = [sys.executable, "-m", "littlebit_runtime.coconut_server", "--model", str(model.path),
                       "--device", model.backend.removeprefix("coconut-"), "--alias", model.id, "--ctx-size", str(ctx), *addr]
        elif self.plan.mode != "off":
            from .cli import native_binary
            binary = native_binary(model.backend, "lmengine-gguf", root=ROOT)
            options = self.load_options
            batch = min(options.get("batch_size", 128), options.get("ubatch_size", 128), ctx, 512)
            self.effective.update(batch_size=batch, ubatch_size=batch)
            command = [str(binary), "--model", str(model.path), "--alias", model.id, "--ctx-size", str(ctx),
                       "--gpu-layers", "0" if model.backend == "cpu" else str(options.get("gpu_layers", "auto")),
                       "--batch-size", str(batch), *self.plan.args(), *addr]
            advanced = {key: options[key] for key in ("kv_offload", "flash_attn", "rope_freq_scale", "rope_freq_base", "load_mode")
                        if key in options}
            if advanced:
                command += ["--load-options", json.dumps(advanced)]
            if "threads" in options:
                command += ["--threads", str(options["threads"])]
        else:
            from .cli import native_binary
            if self.profile == "basinkv":
                binary = betelgeuse.verify(model, self.load_options)
                companion = ["--ple", str(betelgeuse.companion(model.path))]
            else:
                binary = native_binary(model.backend, "llama-server", root=ROOT)
                if not binary.is_file():
                    raise ValueError(f"Build the {model.backend} backend with bin/lmengine build --backend {model.backend}")
                companion = []
                self.parallel = 2
            flags = runtime_core.native_flags(model.backend, self.effective)
            command = [str(binary), "-m", str(model.path), *companion, "--alias", model.id,
                       "-c", str(ctx), *flags, *addr]
        if model.overlay:
            command += ["--overlay", str(model.overlay)]
        if model.retrained:
            command += ["--retrained", str(model.retrained)]
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        env={**os.environ, "LITTLEBIT_REPORT_MEMORY": "1", "NO_COLOR": "1"},
                                        text=True, errors="replace", start_new_session=True)
        threading.Thread(target=self._read_logs, daemon=True).start()

    def _read_logs(self):
        with self.process.stdout as stream:
            for line in stream:
                if line.startswith("littlebit_apple_plan=") and getattr(self, "apple_worker", False):
                    plan = json.loads(line.partition("=")[2])
                    plan.pop("flags", None)
                    self.effective = {**self.effective, **plan}
                    continue
                progress = re.fullmatch(r"littlebit_loading=(\d{1,20})/(\d{1,20})", line.strip())
                if progress:
                    done, total = map(int, progress.groups())
                    if 0 <= done <= total and total:
                        self.load_progress = {"done": done, "total": total}
                    continue
                self.diagnostics.append(line.rstrip())
                reported = re.search(r"littlebit_model_bytes=(\d+)", line)
                if reported:
                    self.model_bytes = int(reported[1])
                    extra = re.search(r"context_bytes=(\d+) compute_bytes=(\d+)", line)
                    if extra:
                        self.context_bytes, self.compute_bytes = map(int, extra.groups())

    def ready(self, cancelled=None):
        deadline = time.monotonic() + (900 if self.use_ssd or self.model.backend.startswith("coconut-") else 180)
        while time.monotonic() < deadline:
            if cancelled is not None and cancelled():
                raise ValueError("Request cancelled while loading the model")
            if self.process.poll() is not None:
                raise ValueError(f"{self.model.name} exited during load. " + " ".join(list(self.diagnostics)[-4:]))
            conn = HTTPConnection("127.0.0.1", self.port, timeout=2)
            try:
                vision_worker = getattr(self, "vision_worker", False)
                conn.request("GET", "/health" if vision_worker else "/v1/models" if self.model.backend == "mlx" else "/health")
                result = conn.getresponse()
                ready = result.status == 200
                if vision_worker and ready:
                    # MLX-VLM keeps serving /health with HTTP 200 even when
                    # its background model preload has already failed.
                    health = json.loads(result.read())
                    failure = (health.get("preload_failures") or {}).get("text_generation")
                    if failure:
                        reason = failure.get("error") if isinstance(failure, dict) else failure
                        raise ValueError(f"Could not load {self.model.name}. {reason or 'Model preload failed.'}")
                    ready = health.get("model_ready", False)
                if ready and (self.model.backend != "mlx" or self.model_bytes is not None):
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


def chat_storage(model, saved, body):
    """Use the same per-conversation offload settings for preload and first send."""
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
    return use_ssd, ram_budget_gb


class WorkerSlot:
    """One independently loadable worker and its lifecycle lock."""

    def __init__(self, ctx, pool=None):
        self.pool = pool or WorkerPool()
        self.resident = self.session_ctx = None
        self.ctx = ctx
        self.worker = None
        self.lock = threading.Lock()
        self.closing = threading.Event()

    def select(self, model, use_ssd=False, ram_budget_gb=None, cancelled=None, load_options=None):
        if not model.available:
            raise ValueError(model.reason or "This checkpoint is unavailable")
        if self.closing.is_set():
            raise ValueError("The local chat server is stopping")
        if cancelled is not None and cancelled():
            raise ValueError("Request cancelled while loading the model")
        return self.pool.acquire(self, Worker, model, use_ssd, ram_budget_gb, load_options, cancelled)

    def stop(self):
        self.pool.release(self)

    def close(self):
        self.closing.set()
        self.stop()  # Interrupt a pending load or generation.
        with self.lock:
            self.stop()  # Catch a worker spawned during the first stop.

    def worker_status(self):
        worker = self.worker
        alive = worker is not None and worker.process.poll() is None
        state = worker.state if alive else ("error" if worker else "idle")
        if alive and worker.model.backend == "mlx" and worker.model_bytes is None:
            state = "loading"
        entry = self.resident
        active_ctx = (self.session_ctx or self.ctx) if alive else None
        active_load = dict(worker.load_options) if alive and isinstance(getattr(worker, "load_options", None), dict) else {}
        progress = getattr(worker, "load_progress", None) if state == "loading" else None
        return {"active": worker.model.id if worker else None,
                "status": state,
                "shared": bool(entry and len(entry.owners) > 1),
                "worker_pid": worker.process.pid if alive and type(worker.process.pid) is int else None,
                "load_progress": progress if isinstance(progress, dict) else None,
                "default_ctx": self.ctx,
                "active_ctx": active_ctx,
                "active_load_options": active_load,
                "inference": worker.plan.describe() if alive and isinstance(getattr(worker, "plan", None), modes.InferencePlan) else None,
                "effective_options": worker.effective if alive and isinstance(getattr(worker, "effective", None), dict) else active_load,
                "model_bytes": worker.model_bytes if alive else None,
                "context_bytes": worker.context_bytes if alive and isinstance(getattr(worker, "context_bytes", None), int) else None,
                "compute_bytes": worker.compute_bytes if alive and isinstance(getattr(worker, "compute_bytes", None), int) else None,
                "rss_bytes": resident_tree_bytes(worker.process.pid) if alive and getattr(worker, "use_ssd", False) else
                             resident_bytes(worker.process.pid) if alive else None,
                "ssd_active": bool(alive and getattr(worker, "use_ssd", False)),
                "ram_budget_gb": getattr(worker, "ram_budget_gb", None) if alive else None}


class Engine(WorkerSlot):
    def __init__(self, directory, backend, ctx=None):
        self.auto_context = ctx is None
        if ctx is None:
            ctx = 4096
        self.directory, self.native_backend = Path(directory).resolve(), backend
        log_dir = ROOT if self.directory == ROOT / "models" else self.directory
        self.request_log = RequestLog(log_dir / "log.txt")
        self.folders = ModelFolders(self.directory)
        self.library = variants.restore(self.directory, self.folders.scan(discover, backend))
        super().__init__(ctx)
        self.scheduler = Scheduler(self, WorkerSlot(ctx, self.pool))
        self.packing = packing.PackingJobs(self)
        self.settings = SettingsStore(self.directory)
        self.hub = None
        self._hub_lock = threading.Lock()
        self._library_lock = threading.RLock()
        self._scan_lock = threading.Lock()
        self._last_scan = time.monotonic()
        self.local_api = None
        self._api_lock = threading.Lock()

    def load_options(self, model, params):
        options = {k: v for k, v in params.items() if k in LOAD_KEYS - {"use_ssd", "ram_budget_gb"}}
        # MLX grows its cache as tokens arrive. Do not allocate a native-size
        # context on fixed-buffer backends or override an explicit window.
        if (self.auto_context and model.backend == "mlx" and model.native_context
                and params.get("max_tokens") == -1 and "context_length" not in options):
            options["context_length"] = apple.capacity(model, options)
        return options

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
        with self._library_lock:
            fresh = variants.restore(self.directory, self.folders.scan(discover, self.native_backend))
            if not self.closing.is_set():
                self.library = fresh

    def folder_status(self, change=None):
        with self._library_lock:
            focus = None
            if change is not None:
                focus = self.folders.change(change)
                self.refresh_library()
            return self.folders.describe(self.library, focus)

    def shutdown(self):
        self.closing.set()
        self.packing.close()
        with self._api_lock:
            if self.local_api is not None:
                self.local_api.stop()
        with self._hub_lock:
            if self.hub is not None:
                self.hub.close()
        for slot in self.scheduler.chat:
            slot.close()

    def ssd_available(self):
        try:
            from .ssd import available
            return available(next((m.backend for m in self.library.values() if m.id.startswith("gguf/")), "auto"))
        except (ImportError, OSError, ValueError):
            return False

    def load_chat(self, model_id, body, cancelled):
        """Warm the persistent chat slot without creating a conversation or generating tokens."""
        with self.scheduler.changed:
            model = self.library.get(model_id) if isinstance(model_id, str) else None
            if model is None:
                raise ValueError("Select an available local model.")
            if any(slot.lock.locked() for slot in self.scheduler.chat) or not self.lock.acquire(blocking=False):
                raise SchedulingError("Another reply or load is in progress. Try again when it finishes.", 409)
        try:
            saved = self.settings.get_model_params("chat", model_id)
            use_ssd, budget = chat_storage(model, saved, body)
            modes.validate_load(model, saved, use_ssd)
            self.select(model, use_ssd=use_ssd, ram_budget_gb=budget,
                        load_options=self.load_options(model, saved), cancelled=cancelled)
        finally:
            self.lock.release()

    def eject_chat(self, model_id):
        # Releasing the primary lease leaves any API lease intact.
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("Choose the loaded chat model to eject.")
        if not self.lock.acquire(blocking=False):
            raise SchedulingError("Stop the current chat request before ejecting the model.", 409)
        try:
            if not self.worker or self.worker.model.id != model_id:
                raise SchedulingError("The loaded chat model changed. Check the model name and try again.", 409)
            self.stop()
        finally:
            self.lock.release()

    def chat_status(self):
        stats = [slot.worker_status() for slot in self.scheduler.chat]
        with self.scheduler.changed:
            pinned = tuple(self.scheduler.pinned)
        api = [slot.worker_status() for slot in pinned if slot.model.id not in {row["active"] for row in stats}]
        return {**stats[0], "workers": [row for row in stats if row["active"]],
                "server_workers": [row for row in api if row["status"] == "ready"],
                "scheduler": self.scheduler.status(), "can_eject": True}

    def status(self):
        self.refresh_if_due()
        # A completed job must only be paired with an inventory that includes
        # its published output. The publisher updates the library first.
        job = self.packing.status()
        return {**self.chat_status(), "auto_context": self.auto_context,
                "models": [m.describe() for m in self.library.values()],
                "ssd_available": self.ssd_available(), "packing": job}


class Handler(BaseHTTPRequestHandler):
    trace = None
    response_status = None

    def server_request(self, action=None, body=None):
        from .local_server import ServerError
        try:
            service = self.server.engine.get_local_api()
            if action is None:
                return self.reply(200, {**service.status(), "log": self.server.engine.request_log.snapshot()})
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
            elif action == "cancel":
                service.cancel_load(body.get("model"), body.get("load_id"))
            elif action == "unload":
                if "model" in body and not isinstance(body["model"], str):
                    raise ValueError("model must be a string")
                service.unload(body.get("model"))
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
        # The disconnect watcher closes the upstream socket to stop generation.
        # Its EOF is an expected cancellation when the client has gone away.
        if self.disconnected():
            return
        self.response_status = 502
        try:
            line = b"data: " + json.dumps({"error": {"message": message}}).encode() + b"\n\n"
            if self.trace:
                self.trace.output(line, streamed=True, status=self.response_status)
            self.wfile.write(line)
            self.wfile.flush()
        except OSError:
            pass

    def watch_disconnect(self, upstream, done, closing):
        while not done.is_set():
            try:
                readable, _, _ = select.select([self.connection], [], [], 0.2)
                if closing.is_set() or (readable and not self.connection.recv(1, socket.MSG_PEEK)):
                    upstream.shutdown(socket.SHUT_RDWR)
                    return
                if readable:
                    done.wait(0.2)
            except (OSError, ValueError):
                return

    def reply(self, status, data, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode("utf-8")
        if self.trace:
            self.trace.output(data, status=status)
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)
        self.response_status = status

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
                    raw_params = editor_params(body["params"])
                else:
                    raw_params = {}
                if raw_params.get("use_ssd") is True:
                    if not (engine.library[model_id].ssd or {}).get("eligibleMoE"):
                        raise ValueError("InferSSD requires a supported routed-expert MoE GGUF; this model is ineligible")
                before = {} if body.get("replace") else engine.settings.get_model_params(scope, model_id)
                if scope == "chat" and body.get("replace") and "optimization" not in raw_params:
                    profile = engine.settings.get_model_params(scope, model_id).get("optimization")
                    if profile:
                        raw_params["optimization"] = profile
                candidate = compact_params({**before, **raw_params})
                modes.validate_load(engine.library[model_id], candidate, candidate.get("use_ssd", False))
                saved = engine.settings.set_model_params(
                    scope, model_id, raw_params, replace=bool(body.get("replace", False))
                )
            else:
                raise ValueError("Unknown settings action")
            if body.get("apply") is True and scope == "chat" and model_id in engine.library:
                try:
                    engine.load_chat(model_id, {}, self.disconnected)
                except SchedulingError as error:
                    return self.reply(error.status, {"error": {"message": str(error)}})
                except ValueError:
                    if self.disconnected():
                        return
                    raise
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
                if preset:
                    modes.validate_load(engine.library[model_id], preset["params"], preset["params"].get("use_ssd", False))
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
        elif path == "/api/chat/runtime":
            self.reply(200, self.server.engine.chat_status())
        elif path in ("/api/littlebit", "/api/variants"):
            self.reply(200, self.server.engine.packing.status())
        elif path == "/api/variants/log":
            query = parse_qs(route.query)
            try:
                log = self.server.engine.packing.training_log(
                    query.get("job_id", [""])[0], int(query.get("after", ["0"])[0])
                )
            except ValueError:
                return self.reply(400, {"error": {"message": "Invalid training log position."}})
            if log is None:
                return self.reply(404, {"error": {"message": "This training log is no longer available."}})
            self.reply(200, log)
        elif path == "/api/folders":
            self.reply(200, self.server.engine.folder_status())
        elif path == "/api/settings":
            self.reply(200, self.server.engine.settings.snapshot())
        elif path == "/api/server":
            self.server_request()
        elif path == "/api/server/log":
            ident = parse_qs(route.query).get("request", [""])[0]
            detail = self.server.engine.request_log.detail(ident)
            if detail is None:
                return self.reply(404, {"error": {"message": "Raw data expired."}})
            self.reply(200, detail)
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
        if self.path != "/v1/chat/completions":
            return self.handle_post()
        self.trace = self.server.engine.request_log.start(getattr(self, "_settings_scope", "chat"))
        self.response_status = None
        try:
            self.handle_post()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self.trace.finish(self.response_status)
            self.trace = None

    def handle_post(self):
        if self.path == "/api/attachments":
            try:
                return self.reply(200, attachments.extract(self._read_json_body(15 * 1024 * 1024, "Attachment")))
            except OverflowError as error:
                return self.reply(413, {"error": {"message": str(error)}})
            except (ValueError, TypeError) as error:
                return self.reply(400, {"error": {"message": str(error)}})
        if self.path in ("/api/chat/load", "/api/chat/eject", "/api/models/delete", "/api/littlebit", "/api/variants", "/api/folders", "/api/hub/download", "/api/hub/cancel", "/api/settings",
                         "/api/presets", "/api/presets/apply", "/api/presets/delete") or self.path.startswith("/api/server/"):
            try:
                body = self._read_json_body(65536, "Control request")
            except OverflowError as error:
                return self.reply(413, {"error": {"message": str(error)}})
            except (ValueError, TypeError):
                return self.reply(400, {"error": {"message": "Expected a valid JSON request"}})
            if self.path in ("/api/chat/load", "/api/chat/eject", "/api/models/delete"):
                try:
                    engine = self.server.engine
                    if not isinstance(body, dict):
                        raise ValueError("Expected a model request.")
                    if self.path == "/api/models/delete":
                        from .model_removal import remove_model
                        return self.reply(200, remove_model(engine, body))
                    if self.path == "/api/chat/load":
                        engine.load_chat(body.get("model"), body, self.disconnected)
                    else:
                        engine.eject_chat(body.get("model"))
                    return self.reply(200, engine.chat_status())
                except (ValueError, RuntimeError, OSError) as error:
                    if self.disconnected():
                        return
                    return self.reply(400, {"error": {"message": str(error)}})
                except SchedulingError as error:
                    return self.reply(error.status, {"error": {"message": str(error)}})
            if self.path in ("/api/littlebit", "/api/variants"):
                try:
                    if not isinstance(body, dict):
                        raise ValueError("Expected a model request.")
                    jobs = self.server.engine.packing
                    percent = body.get("littlebit_percent")
                    action = body.get("action", "start")
                    if action == "cancel":
                        job = jobs.cancel(body.get("job_id"))
                    elif action == "preview" and self.path == "/api/variants":
                        job = jobs.preview(body.get("model"), body.get("features"), percent)
                    elif action == "retrain" and self.path == "/api/variants":
                        job = jobs.retrain(body.get("model"), body.get("epochs"))
                    elif action == "conversion_options" and self.path == "/api/variants":
                        job = jobs.conversion_options(body.get("model"))
                    elif action == "convert" and self.path == "/api/variants":
                        job = jobs.convert(body.get("model"), body.get("format"), body.get("precision"))
                    elif action == "start":
                        if self.path == "/api/variants":
                            if not isinstance(body.get("features"), list):
                                raise ValueError("Choose one or more features.")
                            job = jobs.start(body.get("model"), body["features"], percent)
                        else:
                            job = jobs.start(body.get("model"), littlebit_percent=percent)
                    else:
                        raise ValueError("Unknown model action.")
                    return self.reply(200, job)
                except (OSError, RuntimeError, ValueError, TypeError) as exc:
                    return self.reply(400, {"error":{"message":str(exc)}})
            if self.path == "/api/folders":
                try:
                    if not isinstance(body, dict):
                        raise ValueError("Expected a folder action.")
                    if body == {"action": "open"}:
                        self.server.engine.folders.open_primary()
                        return self.reply(200, {"opened": True})
                    return self.reply(200, self.server.engine.folder_status(body))
                except (OSError, RuntimeError, ValueError) as exc:
                    return self.reply(400, {"error":{"message":str(exc)}})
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
            body = self._read_json_body(32 * 1024 * 1024, "Chat")
        except OverflowError as error:
            return self.reply(413, {"error": {"message": str(error)}})
        except (ValueError, TypeError) as error:
            return self.reply(400, {"error": {"message": str(error)}})
        self.trace.received(body)
        return self.chat_request(body)

    def native_trace(self, worker, event, *, streamed=False):
        # On the final chunk (or a plain completion) expose the profile which
        # actually ran, including when the caller did not request raw tokens.
        profile = getattr(worker, "profile", "off")
        managed = getattr(worker, "apple_worker", False) is True
        finished = not streamed or event.get("usage") or any(c.get("finish_reason") for c in event.get("choices", []))
        if finished and isinstance(profile, str) and profile != "off":
            timings = event.get("timings") or {}
            selected = profile.split("+")
            report = {"profile":profile, "profiles":selected, "prompt_cache_mib":worker.effective.get("cache_mib")}
            if managed:
                report.update(backend=worker.model.backend, kv_bits=worker.effective.get("kv_bits"),
                              sparse=worker.effective.get("sparse", False))
            if "repeat" in selected:
                drafted, accepted = timings.get("draft_n", 0), timings.get("draft_n_accepted", 0)
                report.update(method="ngram" if managed and worker.model.backend == "mlx" else "ngram-mod",
                              drafted=drafted, accepted=accepted,
                              acceptance_rate=accepted / drafted if drafted else None)
            event["optimization"] = report
        verbose = event.pop("__verbose", None)
        if isinstance(verbose, dict) and "prompt" in verbose:
            tokens = verbose.get("tokens", [])
            completion_tokens = ((event.get("usage") or {}).get("completion_tokens")) or 0
            if not tokens and streamed and (getattr(worker, "use_ssd", False) or
                    (profile == "basinkv" and not managed)) and completion_tokens > 0:
                event["raw"] = {
                    "prompt": verbose["prompt"],
                    "response": None,
                    "response_token_ids": [],
                    "protocol": "bel-server-stream" if profile == "basinkv" else "llama-server-ssd-stream-unpatched",
                    "note": ("This Betelgeuse worker did not report raw token IDs. Try a non-streamed request."
                             if profile == "basinkv" else
                             "Streamed InferSSD mode does not expose generated token IDs. Try a non-streamed request."),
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

    def _gguf_count_tokens(self, worker, candidate_messages, chat_template_kwargs=None, tool_options=None):
        tpl_body = {"messages": candidate_messages, **(tool_options or {})}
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

    def chat_request(self, body, *, target=None, loaded_worker=None):
        engine = self.server.engine
        scope = getattr(self, "_settings_scope", "chat")
        try:
            if not isinstance(body, dict):
                raise ValueError("Expected a chat request")
            model = loaded_worker.model if loaded_worker else engine.library.get(body.get("model"))
            if model is None:
                raise ValueError("Select an available local model")
            if not model.available:
                raise ValueError(model.reason or "This checkpoint is unavailable")
            settings_store = getattr(engine, "settings", None)
            saved = settings_store.get_model_params("chat", model.id) if (scope == "chat" and settings_store) else {}
            use_ssd, ram_budget_gb = chat_storage(model, saved, body)
            can_see = vision.available(model) and saved.get("optimization", "off") == "off"
            messages = chat_format.template_messages(model, body.get("messages"), allow_images=can_see)
            tool_options = tool_calls.tool_options(body)
            if body.get("max_completion_tokens") is not None:
                if body.get("max_tokens") is not None and body["max_tokens"] != body["max_completion_tokens"]:
                    raise ValueError("Specify either max_tokens or max_completion_tokens")
                body = {**body, "max_tokens": body["max_completion_tokens"]}
            if "include_raw" in body and type(body["include_raw"]) is not bool:
                raise ValueError("include_raw must be a boolean")
            if "stream" in body and not isinstance(body["stream"], bool):
                raise ValueError("stream must be a boolean")
            if "stream_options" in body and (not isinstance(body["stream_options"], dict) or
                    any(key != "include_usage" for key in body["stream_options"]) or
                    not isinstance(body["stream_options"].get("include_usage"), bool)):
                raise ValueError("stream_options must contain a boolean include_usage")
            merged_params = merge_chat_and_request(saved, body)
            if scope == "chat":
                merged_params.setdefault("max_tokens", 512)
            if loaded_worker is None:
                modes.validate_load(model, merged_params, use_ssd)
        except (ValueError, TypeError) as error:
            return self.reply(400, {"error": {"message": str(error)}})
        try:
            tokens = None
            if model.id.startswith("gguf/"):
                # Both bounds are enforced below. Without either bound the
                # request runs alone, including unlimited generations.
                max_input = merged_params.get("max_input_tokens")
                max_output = merged_params.get("max_tokens", -1)
                if max_input and max_output > 0:
                    tokens = max_input + max_output
            with engine.scheduler.schedule(model.id, self.disconnected, target=target, tokens=tokens) as slot:
                if target is None and engine.library.get(model.id) != model:
                    raise SchedulingError("The selected model changed. Refresh the model list.", 409)
                if target is not None and (target.worker is not loaded_worker or
                        target.closing.is_set() or loaded_worker.process.poll() is not None):
                    raise SchedulingError("This model is no longer loaded.")
                result = self._forward_chat(body, model, messages, tool_options, merged_params, slot, loaded_worker,
                                            use_ssd, ram_budget_gb)
            # A client may reload or unload immediately after the response.
            # Publish completion only after the scheduler releases the slot.
            if result is True:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self.response_status = 200
            elif result is not None:
                self.reply(*result)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except SchedulingError as error:
            if not self.disconnected():
                self.reply(error.status, {"error": {"message": str(error)}})

    def _forward_chat(self, body, model, messages, tool_options, merged_params, slot, worker, use_ssd, ram_budget_gb):
        conn = None
        response = None
        started = False
        done = threading.Event()
        try:
            if worker is None:  # Only web chat may load a model on demand.
                load = self.server.engine.load_options(model, merged_params)
                worker = slot.select(model, use_ssd=use_ssd, ram_budget_gb=ram_budget_gb,
                                     cancelled=self.disconnected, load_options=load)
            if any(isinstance(m.get("content"), list) for m in messages) and not getattr(worker, "vision_worker", False):
                raise ClientInputError("This loaded worker accepts text only. Turn Optimize off and load the original vision model.")
            effective_ctx = slot.session_ctx or slot.ctx
            context_window = effective_ctx
            if isinstance(getattr(worker, "plan", None), modes.InferencePlan):
                effective_ctx -= worker.plan.latent_steps
                if effective_ctx <= 1:
                    raise ClientInputError("Increase context length to fit the latent steps and prompt.")
            plan = getattr(worker, "plan", None)
            try:
                chat_kwargs = chat_format.template_options(
                    model, plan if isinstance(plan, modes.InferencePlan) else None,
                    merged_params, body.get("chat_template_kwargs"),
                )
            except ValueError as error:
                raise ClientInputError(str(error)) from error
            if model.architecture in modes.QWEN4:
                # Qwen's published text decoding settings. Keep saved and client overrides.
                thinking = chat_kwargs["enable_thinking"]
                merged_params.setdefault("temperature", 1.0 if thinking else 0.7)
                merged_params.setdefault("top_p", 0.95 if thinking else 0.8)
                merged_params.setdefault("top_k", 20)
                if not thinking:
                    merged_params.setdefault("presence_penalty", 1.5)
            if tool_options or any(m.get("tool_calls") or m["role"] == "tool" for m in messages):
                if model.backend.startswith("coconut-") or (
                    model.id.startswith("gguf/") and isinstance(plan, modes.InferencePlan) and plan.mode != "off"
                ):
                    raise ClientInputError("This worker does not support function tools")
            max_input = merged_params.get("max_input_tokens")
            overflow = merged_params.get("overflow_policy", "error")
            prompt_tokens = None
            smaller = slot.resident is not None and context_window < slot.resident.capacity
            if model.id.startswith("gguf/") and (max_input is not None or overflow == "truncate" or smaller):
                if overflow == "truncate":
                    if max_input is not None:
                        limit = min(max_input, max(1, effective_ctx - 1))
                    else:
                        reserve = merged_params.get("max_tokens", 512)
                        if reserve < 1 or reserve >= effective_ctx:
                            reserve = max(1, min(512, effective_ctx // 4))
                        limit = max(1, effective_ctx - min(reserve, max(1, effective_ctx - 1)))
                    try:
                        messages, _, prompt_tokens = truncate_messages(
                            messages,
                            lambda msgs: self._gguf_count_tokens(worker, msgs, chat_kwargs, tool_options),
                            limit,
                        )
                    except ClientInputError:
                        raise
                    except ValueError as err:
                        raise ClientInputError(str(err)) from err
                else:
                    prompt_tokens = self._gguf_count_tokens(worker, messages, chat_kwargs, tool_options)
                    if max_input is not None and prompt_tokens > max_input:
                        raise ClientInputError(
                            f"Prompt uses {prompt_tokens} tokens, exceeding max_input_tokens ({max_input}). "
                            f"Shorten the prompt or switch overflow_policy to 'truncate'."
                        )

            if smaller and model.id.startswith("gguf/"):
                remaining = effective_ctx - prompt_tokens
                if remaining < 1:
                    raise ClientInputError("Prompt exceeds the selected context window")
                cap = merged_params.get("max_tokens", -1)
                merged_params["max_tokens"] = remaining if cap < 0 else min(cap, remaining)
            mlx_experimental = model.backend == "mlx" and not getattr(worker, "vision_worker", False) and (getattr(worker, "apple_worker", False) is True or
                                 model.overlay or model.architecture in modes.QWEN4 or
                                 isinstance(plan, modes.InferencePlan) and plan.mode != "off")
            backend_kind = ("hf" if mlx_experimental else "mlx" if model.backend == "mlx"
                            else "torch" if model.backend.startswith("torch-")
                            else "hf" if model.backend.startswith("hf-")
                            else "coconut" if model.backend.startswith("coconut-")
                            else "gguf")
            payload = {k: body[k] for k in ("stream", "stream_options", "include_raw") if k in body}
            payload.update(tool_options)
            if smaller and backend_kind != "gguf":
                payload["session_ctx"] = context_window
            payload.update(translate_generation_payload(
                merged_params, backend=backend_kind, context_length=effective_ctx, prompt_tokens=prompt_tokens,
            ))
            if chat_kwargs:
                payload["chat_template_kwargs"] = chat_kwargs
            if backend_kind != "gguf":
                if max_input is not None:
                    payload["max_input_tokens"] = max_input
                if "overflow_policy" in merged_params:
                    payload["overflow_policy"] = overflow
            payload.update(model=str(model.path) if backend_kind == "mlx" else model.path.name if use_ssd else model.id,
                           messages=messages)
            if backend_kind == "gguf":
                payload["cache_prompt"] = False
            if model.backend != "mlx":
                payload["timings_per_token"] = True
            native_trace = body.get("include_raw") and model.id.startswith("gguf/")
            profile = getattr(worker, "profile", "off")
            report = native_trace or (isinstance(profile, str) and profile != "off")
            if native_trace:
                payload.update(verbose=True, return_tokens=True)
            conn = HTTPConnection("127.0.0.1", worker.port, timeout=300)
            self.trace.dispatch(worker.model.id)
            conn.request("POST", self.path, json.dumps(payload), {"Content-Type": "application/json"})
            if conn.sock is not None:
                threading.Thread(target=self.watch_disconnect, args=(conn.sock, done, slot.closing), daemon=True).start()
            response = conn.getresponse()
            if response.status != HTTPStatus.OK or not payload.get("stream"):
                data = response.read()
                if response.status == HTTPStatus.OK and report:
                    data = self.native_trace(worker, json.loads(data), streamed=False)
                return response.status, data, "application/json"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-LMEngine-Context", str(context_window))
            if "max_tokens" in merged_params:
                self.send_header("X-LMEngine-Max-Tokens", str(merged_params["max_tokens"]))
            self.end_headers()
            started = True
            for line in response:
                if line.startswith(b"data:") and line[5:].strip() == b"[DONE]":
                    self.trace.output(b"data: [DONE]\n\n", streamed=True)
                    return True
                if report and line.startswith(b"data:"):
                    event = self.native_trace(worker, json.loads(line[5:]), streamed=True)
                    line = b"data: " + json.dumps(event).encode() + b"\n"
                if line.startswith(b"data:"):
                    self.trace.output(line + b"\n", streamed=True)
                self.wfile.write(line)
                self.wfile.flush()
            self.stream_error("The model stream ended before completion")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except LoadConflict as error:
            return 409, {"error": {"message": str(error)}}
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


def main(argv):
    from littlebit_runtime.cli import native_default
    parser = argparse.ArgumentParser(prog="LMengine web", description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--backend", choices=("cpu", "metal", "cuda"), default=native_default(), help="GGUF inference backend")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ctx-size", type=int, help="Set a default context window (otherwise 4096, native on unlimited MLX)")
    args = parser.parse_args(argv)
    if not args.models_dir.is_dir() or (args.ctx_size is not None and args.ctx_size < 1):
        parser.error("Supply an existing models directory and a positive context length")
    serve(Engine(args.models_dir.resolve(), args.backend, args.ctx_size), args.port)


def serve(engine, port):
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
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
