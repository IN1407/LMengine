"""One-click LittleBit export and experimental, untrained factor initialization.

Conversion runs in a separate offline process. Only the library owner may pick
an output path, and only inspected weights and manifests are published.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DENSE = frozenset({"llama", "qwen2", "qwen3", "gpt2"})
PROJECTION = re.compile(r"blk\.\d+\.(?:attn_(?:q|k|v|output)|ffn_(?:up|down|gate))\.weight")
EXPERIMENT = (
    "Create a separate GGUF. On decoders with 8 or more layers, pack only the middle "
    "eighth of feed-forward up projections to limit quality loss."
)


def middle_layers(depth):
    """Keep the input and output layers intact on normal-size decoders."""
    if depth < 8:
        return None
    count = (depth + 7) // 8
    start = (depth - count) // 2
    return range(start, start + count)


def gguf_targets(reader):
    names = {tensor.name for tensor in reader.tensors if PROJECTION.fullmatch(tensor.name)}
    depth = 1 + max((int(name.split(".")[1]) for name in names), default=-1)
    layers = middle_layers(depth)
    if layers is None:
        return names
    return names.intersection(f"blk.{i}.ffn_up.weight" for i in layers)


def describe(model):
    from .convert import PACKED_ARCHES

    is_gguf = model.id.startswith("gguf/")
    if getattr(model, "overlay", None):
        return {"action": "use", "experimental": True, "reason": "Using packed LittleBit projections."}
    if not is_gguf and model.available and not model.littlebit:
        from .overlays import supported

        if supported(model):
            return {
                "action": "overlay",
                "experimental": True,
                "reason": (
                    "Pack the shared experts only. Attention and routed experts retain their original weights."
                    if model.architecture.startswith("qwen4")
                    else "Pack selected projections and share the remaining original weights."
                ),
            }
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
        reason = f"LittleBit has no compatible projection adapter for {model.architecture or 'this decoder'} on {model.backend}."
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

        reason = complete_weights(path, allow_unindexed=True, external=True)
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


def estimate_gguf(model):
    if model.path.is_dir():
        size = sum(p.stat().st_size for p in model.path.glob("*.safetensors"))
        return max(size, 1), size * 2
    import gguf

    size, largest = 0, 0
    reader = gguf.GGUFReader(model.path)
    targets = gguf_targets(reader)
    for tensor in reader.tensors:
        if tensor.name in targets:
            columns, rows = map(int, tensor.shape)
            rank = factor_rank(rows, columns)
            size += 2 * (
                18 * (rows * ((rank + 127) // 128) + rank * ((columns + 127) // 128))
                + 4 * (rows + columns + rank)
                + 512
            )
            largest = max(largest, rows * columns)
        else:
            size += tensor.data.nbytes
    if not largest:
        raise ValueError("No compatible GGUF projections were found.")
    return size + int(reader.data_offset), largest * 24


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

    def _plan(self, ident, requested):
        from dataclasses import replace

        from . import modes, variants

        library = self.owner.library
        model = library.get(ident) if isinstance(ident, str) else None
        if model is None:
            raise ValueError("Select a model in this library.")
        base = library[model.source_id] if model.source_id else model
        info = describe(base)
        if requested is None and info["action"] == "export":
            result = dict(added=[], already=["littlebit"], features=["littlebit"])
            pack = True
        else:
            result = variants.select(model, ["littlebit"] if requested is None else requested)
            pack = "littlebit" in result["added"]
        result.update(model=ident, reused=False, estimated_bytes=0)
        target = result["features"]
        if not result["added"] and not pack:
            return (
                dict(result, output=ident, reused=True, experimental=info.get("experimental", False)),
                base,
                None,
            )
        if pack and info["action"] == "unavailable":
            raise ValueError(info["reason"])
        stamp = variants.fingerprint(base)
        action = info["action"] if pack else None
        if action == "overlay":
            cached = variants.overlay_path(self.owner.directory, stamp)
            if cached.exists():
                from .overlays import validate

                validate(cached, stamp)
                action = None
        if action in ("initialize", "export"):
            if len(target) > 1:
                probe = replace(base, id="gguf/packed", backend=self.owner.native_backend)
                reason = modes.unsupported_reason(probe)
                if reason:
                    raise ValueError(reason)
            fingerprint = _fingerprint(base.path, action)
            name = re.sub(r"[^\w.-]+", "-", base.path.stem).strip(".-")[:54] or "model"
            label = re.sub(r"[/\\\x00-\x1f]+", "-", variants.base_name(base)).strip(". ")
            label = label.encode("utf-8")[:220].decode("utf-8", errors="ignore") or name
            directory = self.owner.directory / "LittleBit"
            if directory.is_symlink() or directory.resolve() != directory:
                raise ValueError("LittleBit output must be a local directory inside the primary library.")
            dest = directory / f"{name}-{fingerprint[:16]}"
            filename = f"{label}-littlebit.gguf"
            if dest.is_symlink():
                raise ValueError("Cannot reuse linked conversion output.")
            if dest.exists():
                manifest = dest / ".lmengine-pack.json"
                if manifest.is_symlink() or not manifest.is_file():
                    raise ValueError("Unrelated output exists. No files were replaced.")
                saved = json.loads(manifest.read_text())
                legacy = name + (
                    "-LittleBit-experimental.gguf" if info["experimental"] else "-LittleBit.gguf"
                )
                if (
                    not isinstance(saved, dict)
                    or saved.get("source") != fingerprint
                    or saved.get("name") not in (filename, legacy, f"{name}-littlebit.gguf")
                ):
                    raise ValueError("Invalid packed model manifest.")
                filename = saved["name"]
                key = "gguf/" + (dest / filename).relative_to(self.owner.directory).as_posix()
                cached = library.get(key)
                if (
                    not cached
                    or not cached.littlebit
                    or not (dest / filename).is_file()
                    or (dest / filename).is_symlink()
                ):
                    raise ValueError("Incomplete packed output. No files were replaced.")
                base, action = cached, None
                stamp = variants.fingerprint(base)
        if not action:
            for item in library.values():
                if (item.source_id or item.id) == base.id and variants.features(item) == target:
                    return dict(result, output=item.id, reused=True), base, None
            return result, base, (None, stamp, None, None)
        if action == "overlay":
            from .overlays import estimate

            filename, dest, fingerprint = cached.name, cached.parent, stamp
            estimate_bytes, peak = estimate(base.path)
        else:
            estimate_bytes, peak = estimate_gguf(base)
        result.update(estimated_bytes=estimate_bytes, experimental=info["experimental"])
        if shutil.disk_usage(self.owner.directory).free < 2 * estimate_bytes + 32 * 2**20:
            raise ValueError("Insufficient disk space for conversion and staging.")
        from .runtime_core import memory_mib

        ram = memory_mib()
        if ram and peak > ram * 2**20:
            raise ValueError("Insufficient physical memory to factor the largest projection.")
        return result, base, (action, fingerprint, dest, filename)

    def preview(self, ident, requested):
        if requested is None:
            raise ValueError("Select at least one feature.")
        return self._plan(ident, requested)[0]

    def start(self, ident, requested=None):
        from . import variants

        with self.lock:
            if self.owner.closing.is_set():
                raise ValueError("The library is closing.")
            if self.job["status"] == "running":
                keys = ["littlebit"] if requested is None else requested
                if (
                    self.job["model"] == ident
                    and isinstance(keys, list)
                    and all(k in variants.FEATURES for k in keys)
                    and set(keys) == set(self.job["requested"])
                ):
                    return dict(self.job)
                raise ValueError("Finish or cancel the current conversion first.")
            result, base, work = self._plan(ident, requested)
            result["job_id"] = uuid.uuid4().hex
            result["requested"] = ["littlebit"] if requested is None else requested
            if work is None or work[0] is None:
                if work:
                    result["output"] = variants.publish(self.owner, base, result["features"], work[1])
                    self.owner.settings.inherit_generation(ident, result["output"])
                self.job = dict(result, status="done", stage="Ready")
                return dict(self.job)
            self.cancelled.clear()
            self.job = dict(result, status="running", stage="Preparing weights", processed=0, total=0)
            self.thread = threading.Thread(target=self._run, args=(base, *work), daemon=True)
            self.thread.start()
            return dict(self.job)

    def _run(self, model, action, fingerprint, dest, filename):
        from . import variants
        from .ssd import metadata

        overlay = action == "overlay"
        try:
            parent = dest if overlay else dest.parent
            parent.mkdir(parents=True, exist_ok=True)
            if parent.resolve() != parent or (dest / filename).is_symlink():
                raise ValueError("Cannot reuse linked conversion output.")
            with tempfile.TemporaryDirectory(prefix=".packing-", dir=parent) as tmp:
                staging = Path(tmp) / "result"
                staging.mkdir()
                out = staging / filename
                self._convert(model.path, out, action)
                if overlay:
                    from .overlays import validate

                    validate(out, fingerprint)
                    current = variants.fingerprint(model)
                else:
                    if not metadata(out)["littlebit"]:
                        raise ValueError("The conversion produced no packed factors.")
                    current = _fingerprint(model.path, action)
                    (staging / ".lmengine-pack.json").write_text(
                        json.dumps({"source": fingerprint, "name": filename})
                    )
                if current != fingerprint:
                    raise ValueError("Source changed during packing. Retry with the completed checkpoint.")
                with self.lock:
                    if self.cancelled.is_set() or self.owner.closing.is_set():
                        raise ValueError("Cancelled")
                    if parent.resolve() != parent or (dest / filename).exists():
                        raise ValueError("Output path changed during packing.")
                    if overlay:
                        os.link(out, dest / filename)
                        base, stamp = model, fingerprint
                    else:
                        if dest.exists() or dest.is_symlink():
                            raise ValueError("Output directory already exists.")
                        staging.rename(dest)
                        self.owner.refresh_library()
                        key = "gguf/" + (dest / filename).relative_to(self.owner.directory).as_posix()
                        base = self.owner.library.get(key)
                        if base is None or not base.littlebit:
                            raise ValueError("Packed model could not be indexed.")
                        self.owner.settings.inherit_generation(self.job["model"], base.id)
                        stamp = variants.fingerprint(base)
                    target = self.job["features"]
                    key = (
                        base.id
                        if variants.features(base) == target
                        else variants.publish(self.owner, base, target, stamp)
                    )
                    if key != base.id:
                        self.owner.settings.inherit_generation(self.job["model"], key)
                    self.job.update(
                        status="done", output=key, stage="Ready", size=(dest / filename).stat().st_size
                    )
        except Exception as exc:
            with self.lock:
                self.job.update(
                    dict(status="cancelled")
                    if self.cancelled.is_set()
                    else dict(status="error", error=str(exc))
                )

    def _convert(self, source, out, action):
        command = [sys.executable, "-m", "littlebit_runtime.packing", str(source), str(out), action]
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
        try:
            with process:
                for line in process.stdout:
                    if line.startswith("LMENGINE_PROGRESS "):
                        event = json.loads(line.split(" ", 1)[1])
                        with self.lock:
                            self.job.update(
                                stage=event["stage"], processed=event["processed"], total=event["total"]
                            )
                    elif line.strip():
                        diagnostics.append(line.strip()[-300:])
                if process.wait():
                    raise ValueError("LittleBit conversion failed. " + " ".join(diagnostics))
        finally:
            with self.lock:
                self.process = None

    def cancel(self, job_id=None):
        with self.lock:
            if job_id is not None and job_id != self.job.get("job_id"):
                raise ValueError("That conversion is no longer active.")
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


def factor_rank(rows, columns):
    return min(rows, columns, 256, max(8, (rows * columns // (rows + columns + 32) // 2 // 8) * 8))


def decompose(weight):
    """Initialize two scaled binary low-rank terms, the second on the residual.

    Fit row scales to the residual in weight space. This does no fine-tuning.
    Bound rank and work on one projection at a time to limit temporary storage.
    """
    import torch

    if weight.ndim != 2 or not weight.is_floating_point() or not torch.isfinite(weight).all():
        raise ValueError("Expected a finite floating-point projection matrix")
    rows, columns = weight.shape
    if not rows or not columns:
        raise ValueError("Empty projection")
    rank = factor_rank(rows, columns)
    terms = []
    residual = weight.detach().float()
    for index in range(2):
        u, sigma, v = torch.svd_lowrank(residual, q=rank, niter=2)
        root = sigma.clamp_min(0).sqrt()
        u = (u * root).contiguous()
        v = (v * root).T.contiguous()
        _, u2 = _scales(u)
        v1, v2 = _scales(v)
        # Least-squares output calibration for each row with fixed binary
        # factors. This minimizes weight error, not task-level perplexity.
        left = torch.where(u < 0, -1.0, 1.0) * u2
        right = torch.where(v < 0, -1.0, 1.0) * v1[:, None] * v2
        approx = left @ right
        u1 = (approx * residual).sum(1) / approx.square().sum(1).clamp_min(1e-20)
        terms.append((u, v, u1, u2, v1, v2))
        if not index:
            residual = residual - approx * u1[:, None]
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
        targets = gguf_targets(reader)
        total = len(targets)
        if not total:
            raise ValueError("No compatible attention or feed-forward projections found.")
        done = 0
        for tensor in reader.tensors:
            if tensor.name in targets:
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
    depth = params.get("num_hidden_layers", 0)
    layers = middle_layers(depth)
    targets = {f"blk.{i}.ffn_up.weight" for i in layers} if layers else None
    total = len(targets) if targets else depth * 7

    class Initialize(upstream):
        model_arch = upstream.model_arch
        processed = 0

        def modify_tensors(self, data_torch, name, bid):
            # The upstream converter must perform the Q/K permutation first.
            for target, matrix in super().modify_tensors(data_torch, name, bid):
                if target in targets if targets else PROJECTION.fullmatch(target):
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
    parser.add_argument("action", choices=("export", "initialize", "overlay"))
    args = parser.parse_args()
    if (
        args.output.exists()
        or args.output.is_symlink()
        or args.output.suffix != (".safetensors" if args.action == "overlay" else ".gguf")
    ):
        parser.error("Choose a new output path with the correct extension")
    import torch

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(928)
    with torch.inference_mode():
        if args.action == "overlay":
            from .overlays import convert as convert_overlay

            convert_overlay(args.source, args.output, _progress)
            return
        if args.source.is_file() and args.action == "initialize":
            initialize_gguf(args.source, args.output, _progress)
            return
        # A few upstream tokenizer converters opt into remote code. Override
        # that behavior only in this dedicated offline packing process.
        from transformers import AutoTokenizer

        descriptor = vars(AutoTokenizer).get("from_pretrained")
        original = AutoTokenizer.from_pretrained

        def local_tokenizer(*a, **kw):
            kw.update(trust_remote_code=False, local_files_only=True)
            return original(*a, **kw)

        AutoTokenizer.from_pretrained = staticmethod(local_tokenizer)
        try:
            if args.action == "export":
                from .convert import convert

                convert(args.source, args.output, packed=True, use_temp_file=True, progress=_progress)
            else:
                initialize_hf(args.source, args.output, _progress)
        finally:
            if descriptor is None:
                del AutoTokenizer.from_pretrained
            else:
                AutoTokenizer.from_pretrained = descriptor


if __name__ == "__main__":
    main()
