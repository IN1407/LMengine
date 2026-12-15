"""One-click LittleBit export and experimental, untrained factor initialization.

Conversion runs in a separate offline process. Only the library owner may pick
an output path, and only a complete, inspected GGUF is published.
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]
DENSE = frozenset({"llama", "qwen2", "qwen3"})
PROJECTION = re.compile(r"blk\.\d+\.(?:attn_(?:q|k|v|output)|ffn_(?:up|down|gate))\.weight")
EXPERIMENT = (
    "Creates an untrained LittleBit GGUF in the primary library. Quality may drop sharply. "
    "The source stays unchanged."
)


def describe(model):
    from .convert import PACKED_ARCHES

    is_gguf = model.id.startswith("gguf/")
    if is_gguf and model.available and model.littlebit:
        return {
            "action": "use",
            "experimental": bool((model.ssd or {}).get("experimental")),
            "reason": "This GGUF already uses packed LittleBit factors.",
        }
    if (
        model.littlebit
        and model.architecture in PACKED_ARCHES
        and not is_gguf
        and (
            model.available
            or (model.reason or "").startswith("This checkpoint requires the Apple Silicon MLX")
        )
    ):
        return {
            "action": "export",
            "experimental": False,
            "reason": "Export this checkpoint’s existing LittleBit factors to a separate packed GGUF.",
        }
    if not model.available:
        reason = model.reason or "This checkpoint is unavailable."
    elif model.architecture not in DENSE or not (is_gguf or model.backend.startswith("hf-")):
        reason = "Choose a LittleBit checkpoint, or a Llama, Qwen2 or Qwen3 GGUF or dense safetensors model."
    elif is_gguf and re.search(r"-\d{5}-of-\d{5}\.gguf$", model.path.name):
        reason = "LittleBit initialization needs a single GGUF file."
    elif not is_gguf and not any(
        (model.path / name).is_file() for name in ("model.safetensors", "model.safetensors.index.json")
    ):
        reason = "Use local safetensors weights for one-click initialization."
    else:
        return {"action": "initialize", "experimental": True, "reason": EXPERIMENT}
    return {"action": "unavailable", "reason": reason}


def _fingerprint(path, action):
    digest = hashlib.sha256(b"lmengine-littlebit-v1\0" + action.encode() + b"\0" + os.fsencode(path))
    if path.is_symlink() or not path.exists() or path.resolve() != path:
        raise ValueError("LittleBit conversion requires a local source without symbolic links.")
    if path.is_dir():
        from .model_discovery import complete_weights

        reason = complete_weights(path, external=True)
        if reason:
            raise ValueError(reason)
        files = sorted(p for p in path.iterdir() if not p.name.startswith(".") and not p.is_dir())
        for index in path.glob("*.index.json"):
            if index.is_symlink():
                raise ValueError("Use a local shard index without symbolic links.")
            data = json.loads(index.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"Invalid shard index: {index.name}")
            mapping = data.get("weight_map", {})
            if not isinstance(mapping, dict) or any(
                not isinstance(f, str) or Path(f).name != f for f in mapping.values()
            ):
                raise ValueError("One-click packing requires shards directly inside the checkpoint folder.")
    else:
        files = [path]
    for item in files:
        if item.is_symlink() or not item.is_file():
            raise ValueError("LittleBit conversion requires local checkpoint files without symbolic links.")
        st = item.stat()
        digest.update(os.fsencode(item.name) + f"\0{st.st_ino}:{st.st_size}:{st.st_mtime_ns}\0".encode())
    return digest.hexdigest()


class PackingJobs:
    """A single cancellable job per workspace bounds temporary memory and disk use."""

    def __init__(self, owner):
        self.owner = owner
        self.lock = threading.RLock()
        self.job = {"status": "idle"}
        self.cancelled = threading.Event()
        self.thread = self.process = None

    def status(self):
        with self.lock:
            return dict(self.job)

    def start(self, ident):
        model = self.owner.library.get(ident) if isinstance(ident, str) else None
        if model is None:
            raise ValueError("Select a model in this library.")
        info = describe(model)
        with self.lock:
            if self.owner.closing.is_set():
                raise ValueError("The library is closing.")
            if self.job["status"] == "running":
                if self.job["model"] != ident:
                    raise ValueError("Finish or cancel the current LittleBit job first.")
                return dict(self.job)
            if info["action"] == "unavailable":
                raise ValueError(info["reason"])
            if info["action"] == "use":
                self.job = {
                    "status": "done",
                    "model": ident,
                    "output": ident,
                    "experimental": info["experimental"],
                }
                return dict(self.job)
            directory = self.owner.directory / "LittleBit"
            if directory.is_symlink() or directory.resolve() != directory:
                raise ValueError("LittleBit output must be a local directory inside the primary library.")
            directory.mkdir(parents=True, exist_ok=True)
            fingerprint = _fingerprint(model.path, info["action"])
            name = re.sub(r"[^\w.-]+", "-", model.path.stem).strip(".-")[:54] or "model"
            label = "LittleBit-experimental" if info["experimental"] else "LittleBit"
            dest = directory / f"{name}-{fingerprint[:16]}"
            filename = f"{name}-{label}.gguf"
            self.cancelled.clear()
            self.job = {
                "status": "running",
                "model": ident,
                "experimental": info["experimental"],
                "stage": "Preparing weights",
                "processed": 0,
                "total": 0,
            }
            self.thread = threading.Thread(
                target=self._run, args=(model, info["action"], fingerprint, dest, filename), daemon=True
            )
            self.thread.start()
            return dict(self.job)

    def _run(self, model, action, fingerprint, dest, filename):
        from .ssd import metadata

        try:
            if dest.is_symlink() or (dest / filename).is_symlink():
                raise ValueError("Cannot reuse linked conversion output.")
            if not dest.exists():
                with tempfile.TemporaryDirectory(prefix=".packing-", dir=dest.parent) as tmp:
                    # Private staging directory is hidden from all library scans.
                    staging = Path(tmp) / "result"
                    staging.mkdir()
                    out = staging / filename
                    command = [
                        sys.executable,
                        "-m",
                        "littlebit_runtime.packing",
                        str(model.path),
                        str(out),
                        action,
                    ]
                    env = {
                        **os.environ,
                        "HF_HUB_OFFLINE": "1",
                        "TRANSFORMERS_OFFLINE": "1",
                        "HF_DATASETS_OFFLINE": "1",
                        "TOKENIZERS_PARALLELISM": "false",
                    }
                    with self.lock:
                        if self.cancelled.is_set():
                            raise ValueError("Cancelled")
                        self.process = process = subprocess.Popen(
                            command,
                            cwd=ROOT,
                            env=env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            errors="replace",
                        )
                    diagnostics = deque(maxlen=4)
                    with process:
                        for line in process.stdout:
                            if line.startswith("LMENGINE_PROGRESS "):
                                event = json.loads(line.split(" ", 1)[1])
                                with self.lock:
                                    self.job.update(
                                        stage=event["stage"],
                                        processed=event["processed"],
                                        total=event["total"],
                                    )
                            elif line.strip():
                                diagnostics.append(line.strip()[-300:])
                        if process.wait():
                            raise ValueError("LittleBit conversion failed. " + " ".join(diagnostics))
                    if not metadata(out)["littlebit"]:
                        raise ValueError("The conversion produced no packed factors.")
                    if _fingerprint(model.path, action) != fingerprint:
                        raise ValueError(
                            "Source changed during packing. Retry with the completed checkpoint."
                        )
                    (staging / ".lmengine-pack.json").write_text(
                        json.dumps({"source": fingerprint, "name": filename})
                    )
                    with self.lock:
                        if self.cancelled.is_set():
                            raise ValueError("Cancelled")
                        if dest.exists() or dest.is_symlink() or dest.parent.resolve() != dest.parent:
                            raise ValueError("Output path changed during packing.")
                        staging.rename(dest)
            manifest = dest / ".lmengine-pack.json"
            if (
                manifest.is_symlink()
                or not manifest.is_file()
                or json.loads(manifest.read_text()) != {"source": fingerprint, "name": filename}
                or not metadata(dest / filename)["littlebit"]
            ):
                raise ValueError("An unrelated or incomplete output exists. No files were replaced.")
            self.owner.refresh_library()
            key = "gguf/" + (dest / filename).relative_to(self.owner.directory).as_posix()
            if key not in self.owner.library:
                raise ValueError("Packed model was saved but could not be indexed.")
            result = dict(status="done", output=key, stage="Ready", size=(dest / filename).stat().st_size)
        except Exception as exc:
            result = (
                dict(status="cancelled") if self.cancelled.is_set() else dict(status="error", error=str(exc))
            )
        finally:
            with self.lock:
                self.process = None
                self.job.update(result)

    def cancel(self):
        with self.lock:
            if self.job["status"] == "running":
                self.cancelled.set()
                if self.process and self.process.poll() is None:
                    self.process.terminate()
            return dict(self.job)

    def close(self):
        self.cancel()
        if self.thread:
            self.thread.join(timeout=10)
            with self.lock:
                if self.process and self.process.poll() is None:
                    self.process.kill()
            self.thread.join(timeout=5)


def _scales(x):
    """Nonnegative rank-one approximation of the factor magnitudes."""
    import torch

    magnitude = x.abs()
    right = torch.ones(x.shape[1], dtype=x.dtype)
    for _ in range(4):
        left = torch.mv(magnitude, right)
        left = left / left.norm().clamp_min(1e-20)
        right = torch.mv(magnitude.T, left)
        right = right / right.norm().clamp_min(1e-20)
    return torch.mv(magnitude, right), right


def decompose(weight):
    """Initialize two scaled binary low-rank terms, the second on the residual.

    This is an SVD initialization only. No training or calibration is implied.
    Bound rank and work on one projection at a time to limit temporary storage.
    """
    import torch

    if weight.ndim != 2 or not weight.is_floating_point() or not torch.isfinite(weight).all():
        raise ValueError("Expected a finite floating-point projection matrix")
    rows, columns = weight.shape
    if not rows or not columns:
        raise ValueError("Empty projection")
    rank = min(rows, columns, 256, max(8, (rows * columns // (rows + columns + 32) // 2 // 8) * 8))
    terms = []
    residual = weight.detach().float()
    for index in range(2):
        u, sigma, v = torch.svd_lowrank(residual, q=rank, niter=2)
        root = sigma.clamp_min(0).sqrt()
        u = (u * root).contiguous()
        v = (v * root).T.contiguous()
        u1, u2 = _scales(u)
        v1, v2 = _scales(v)
        terms.append((u, v, u1, u2, v1, v2))
        if not index:
            left = torch.where(u < 0, -1.0, 1.0) * u1[:, None] * u2
            right = torch.where(v < 0, -1.0, 1.0) * v1[:, None] * v2
            residual = torch.addmm(residual, left, right, alpha=-1.0)
    return terms


def _projection(writer, name, tensor):
    import gguf
    from .checkpoint import _pack_latent
    from .convert import q1_blocks

    base = name.removesuffix(".weight")
    for i, (u, v, u1, u2, v1, v2) in enumerate(decompose(tensor)):
        suffix = "_r" if i else ""
        for key, matrix in (("u", u), ("v", v)):
            signs = q1_blocks(_pack_latent(matrix.numpy()))
            writer.add_tensor(f"{base}.lb_{key}{suffix}", signs, raw_dtype=gguf.GGMLQuantizationType.Q1_0)
        for key, scale in (("in", v2), ("mid", v1 * u2), ("out", u1)):
            writer.add_tensor(f"{base}.lb_{key}{suffix}", scale.float().numpy())


def _mark(writer):
    writer.add_uint32("littlebit.format_version", 1)
    writer.add_bool("littlebit.experimental", True)
    writer.add_string("littlebit.initialization", "Scaled binary SVD with one residual, untrained")


def _close(writer):
    writer.close()
    if writer.temp_file is not None:
        writer.temp_file.close()


def initialize_gguf(source, output, progress):
    import gguf
    import numpy as np
    import torch

    reader = gguf.GGUFReader(source)
    arch = reader.get_field("general.architecture").contents()
    if arch not in DENSE or any(".lb_" in t.name for t in reader.tensors):
        raise ValueError("Use an ordinary supported GGUF")
    if reader.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError("One-click initialization requires a little-endian GGUF")
    writer = gguf.GGUFWriter(output, arch, use_temp_file=True)
    try:
        for key, field in reader.fields.items():
            if key.startswith(("GGUF.", "split.", "littlebit.")) or key == "general.architecture":
                continue
            if key == "general.alignment":
                writer.add_custom_alignment(field.contents())
                continue
            writer.add_key_value(
                key, field.contents(), field.types[0], field.types[-1] if len(field.types) > 1 else None
            )
        _mark(writer)
        total = sum(bool(PROJECTION.fullmatch(t.name)) for t in reader.tensors)
        if not total:
            raise ValueError("No compatible attention or feed-forward projections found.")
        done = 0
        for tensor in reader.tensors:
            if PROJECTION.fullmatch(tensor.name):
                data = gguf.dequantize(tensor.data, tensor.tensor_type)
                _projection(
                    writer, tensor.name, torch.from_numpy(np.array(data, dtype=np.float32, copy=True))
                )
                done += 1
                progress("Initializing binary factors", done, total)
            else:
                writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
        progress("Writing packed GGUF", done, total)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        _close(writer)


def initialize_hf(source, output, progress):
    import torch

    sys.path.insert(0, str(ROOT / "llama.cpp"))
    from conversion import ModelBase, ModelType, get_model_architecture, get_model_class
    from conversion.base import gguf

    params = ModelBase.load_hparams(source, is_mistral_format=False)
    upstream = get_model_class(get_model_architecture(params, ModelType.TEXT))
    if gguf.MODEL_ARCH_NAMES[upstream.model_arch] not in DENSE:
        raise ValueError("No compatible packed conversion for this decoder.")
    total = params.get("num_hidden_layers", 0) * 7

    class Initialize(upstream):
        model_arch = upstream.model_arch
        processed = 0

        def modify_tensors(self, data_torch, name, bid):
            # The upstream converter must perform the Q/K permutation first.
            for target, matrix in super().modify_tensors(data_torch, name, bid):
                if PROJECTION.fullmatch(target):
                    _projection(self.gguf_writer, target, matrix)
                    self.processed += 1
                    progress("Initializing binary factors", self.processed, total)
                else:
                    yield target, matrix

        def prepare_tensors(self):
            _mark(self.gguf_writer)
            super().prepare_tensors()
            if not self.processed:
                raise ValueError("No supported projections found in model")
            progress("Writing packed GGUF", self.processed, self.processed)

    writer = Initialize(
        source, gguf.LlamaFileType.MOSTLY_F16, output, hparams=params, eager=True, use_temp_file=True
    )
    try:
        with torch.inference_mode():
            writer.write()
    finally:
        _close(writer.gguf_writer)


def _progress(stage, processed, total):
    print("LMENGINE_PROGRESS " + json.dumps(dict(stage=stage, processed=processed, total=total)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("action", choices=("export", "initialize"))
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink() or args.output.suffix != ".gguf":
        parser.error("Choose a new .gguf output path")
    import torch

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(928)
    with torch.inference_mode():
        if args.source.is_file() and args.action == "initialize":
            initialize_gguf(args.source, args.output, _progress)
            return
        # A few upstream tokenizer converters opt into remote code. Override
        # that behavior only in this dedicated offline packing process.
        from transformers import AutoTokenizer
        from unittest.mock import patch

        original = AutoTokenizer.from_pretrained

        def local_tokenizer(*a, **kw):
            kw.update(trust_remote_code=False, local_files_only=True)
            return original(*a, **kw)

        with patch.object(AutoTokenizer, "from_pretrained", local_tokenizer):
            if args.action == "export":
                from .convert import convert

                convert(args.source, args.output, packed=True, use_temp_file=True, progress=_progress)
            else:
                initialize_hf(args.source, args.output, _progress)


if __name__ == "__main__":
    main()
