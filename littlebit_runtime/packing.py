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
import time
import uuid
from collections import deque
from itertools import islice
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DENSE = frozenset({"llama", "qwen2", "qwen3", "gpt2"})
PROJECTION = re.compile(r"blk\.\d+\.(?:attn_(?:q|k|v|output)|ffn_(?:up|down|gate))\.weight")
EXPERIMENT = (
    "Create a separate GGUF. On decoders with 8 or more layers, pack only the middle "
    "eighth of feed-forward up projections to limit quality loss."
)


def middle_layers(depth, percent=None):
    """Select central layers, preserving the old default when coverage is omitted."""
    if not percent and depth < 8:
        return None
    count = max(1, depth * percent // 100) if percent else (depth + 7) // 8
    start = (depth - count) // 2
    return range(start, start + count)


def gguf_targets(reader, percent=None):
    names = {tensor.name for tensor in reader.tensors if PROJECTION.fullmatch(tensor.name)}
    depth = 1 + max((int(name.split(".")[1]) for name in names), default=-1)
    layers = middle_layers(depth, percent)
    if layers is None:
        return names
    if percent:
        return {name for name in names if int(name.split(".")[1]) in layers}
    return names.intersection(f"blk.{i}.ffn_up.weight" for i in layers)


def describe(model):
    from .convert import PACKED_ARCHES
    from .modes import QWEN4

    is_gguf = model.id.startswith("gguf/")
    coverage = "routed" if model.architecture in QWEN4 else "projections"
    if getattr(model, "overlay", None):
        return {
            "action": "use",
            "coverage": coverage,
            "experimental": True,
            "reason": "Change coverage to create a separate variant from the original weights.",
        }
    if not is_gguf and model.available and not model.littlebit:
        from .overlays import supported

        if supported(model):
            return {
                "action": "overlay",
                "coverage": coverage,
                "experimental": True,
                "reason": (
                    "Pack shared experts and optionally include routed experts. Attention stays unchanged."
                    if coverage == "routed"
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
        return {"action": "initialize", "coverage": "layers", "experimental": True, "reason": EXPERIMENT}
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


def estimate_gguf(model, percent=None):
    if model.path.is_dir():
        size = sum(p.stat().st_size for p in model.path.glob("*.safetensors"))
        return max(size, 1), size * 2
    import gguf

    size, largest = 0, 0
    reader = gguf.GGUFReader(model.path)
    targets = gguf_targets(reader, percent)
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
        self._lines = deque(maxlen=4096)
        self._cursor = 0
        self.cancelled = threading.Event()
        self.thread = self.process = None

    def status(self):
        with self.lock:
            return dict(self.job)

    def _log(self, message):
        """Append under the job lock. Keep worker output out of inventory polls."""
        for line in message.splitlines():
            line = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", line).rstrip()
            if line:
                self._lines.append(f"[{time.strftime('%H:%M:%S')}] {line[:1024]}")
                self._cursor += 1

    def training_log(self, job_id, after=0):
        with self.lock:
            if not (self.job.get("retraining") or self.job.get("converting")) or self.job["job_id"] != job_id:
                return None
            if not 0 <= after <= self._cursor:
                raise ValueError("Invalid training log position.")
            first = self._cursor - len(self._lines)
            lines = list(islice(self._lines, max(0, after - first), None))
            return dict(status=self.job["status"], processed=self.job["processed"], total=self.job["total"],
                        lines=lines, cursor=self._cursor, skipped=max(0, first - after))

    def _plan(self, ident, requested, littlebit_percent=None):
        from dataclasses import replace

        from . import modes, variants

        library = self.owner.library
        model = library.get(ident) if isinstance(ident, str) else None
        if model is None:
            raise ValueError("Select a model in this library.")
        if model.retrained:
            raise ValueError("Choose the source variant to change features, or use Retrain to continue.")
        base = library[model.source_id] if model.source_id else model
        info = describe(base)
        percent = model.littlebit_percent
        if littlebit_percent is not None:
            if not info.get("coverage") or (requested is not None and "littlebit" not in requested):
                raise ValueError("Select LittleBit on an original model to adjust coverage.")
            # An omitted value inherits the selected variant. An explicit
            # default must resolve to the original, unsuffixed recipe.
            default = 100 if info["coverage"] == "projections" else 0
            if littlebit_percent == 0 and default == 100:
                raise ValueError("Choose at least 1% projection coverage.")
            percent = None if littlebit_percent == default else littlebit_percent
        if requested is None and info["action"] == "export":
            result = dict(added=[], already=["littlebit"], features=["littlebit"])
            pack = True
        else:
            result = variants.select(model, ["littlebit"] if requested is None else requested)
            if model.overlay and percent != model.littlebit_percent:
                result["already"].remove("littlebit")
                result["added"].append("littlebit")
            pack = "littlebit" in result["added"]
        result.update(model=ident, reused=False, estimated_bytes=0, littlebit_percent=percent)
        target = result["features"]
        suffix = variants.level_suffix(percent)
        result["output_name"] = variants.base_name(base) + "-" + "-".join(target) + suffix
        if info["action"] == "overlay" and (pack or "littlebit" in result["already"]):
            from .overlays import projection_plan

            plan = projection_plan(base.path, percent, mlx=base.backend == "mlx")
            estimate_bytes, peak = plan.pop("estimated_bytes"), plan.pop("peak")
            result.update(plan)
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
            cached = variants.overlay_path(self.owner.directory, stamp, percent)
            if cached.exists():
                from .overlays import validate

                validate(cached, cached.stem)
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
            dest = directory / f"{name}-{fingerprint[:16]}{suffix}"
            filename = f"{label}{suffix}-littlebit.gguf"
            result["output_name"] = f"{label}{suffix}-" + "-".join(target)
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
                    or saved.get("littlebit_percent") != percent
                    or (percent and saved.get("name") != filename)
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
                if (
                    not item.retrained
                    and (item.source_id or item.id) == base.id
                    and variants.features(item) == target
                    and item.littlebit_percent == (None if base.littlebit else percent)
                ):
                    return dict(result, output=item.id, reused=True), base, None
            return result, base, (None, stamp, None, None)
        if action == "overlay":
            filename, dest, fingerprint = cached.name, cached.parent, stamp
        else:
            estimate_bytes, peak = estimate_gguf(base, percent)
            if base.path.is_file():
                result["estimated_savings_bytes"] = base.path.stat().st_size - estimate_bytes
        result.update(estimated_bytes=estimate_bytes, experimental=info["experimental"])
        # Overlay publication hard-links the staged file. GGUF also uses
        # a temporary tensor file during serialization.
        required = estimate_bytes if action == "overlay" else 2 * estimate_bytes
        if shutil.disk_usage(self.owner.directory).free < required + 32 * 2**20:
            raise ValueError("Insufficient disk space for conversion and staging.")
        from .runtime_core import memory_mib

        ram = memory_mib()
        if ram and peak > ram * 2**20:
            raise ValueError("Insufficient physical memory to factor the largest projection.")
        return result, base, (action, fingerprint, dest, filename)

    def preview(self, ident, requested, littlebit_percent=None):
        if requested is None:
            raise ValueError("Select at least one feature.")
        self._validate_percent(littlebit_percent)
        return self._plan(ident, requested, littlebit_percent)[0]

    @staticmethod
    def _validate_percent(value):
        if value is not None and (type(value) is not int or not 0 <= value <= 100):
            raise ValueError("LittleBit coverage must be a whole percentage from 0 to 100.")

    def start(self, ident, requested=None, littlebit_percent=None):
        from . import variants

        self._validate_percent(littlebit_percent)
        with self.lock:
            if self.owner.closing.is_set():
                raise ValueError("The library is closing.")
            if self.job["status"] == "running":
                keys = ["littlebit"] if requested is None else requested
                if (
                    not self.job.get("retraining")
                    and not self.job.get("converting")
                    and self.job["model"] == ident
                    and self.job["requested_percent"] == littlebit_percent
                    and isinstance(keys, list)
                    and all(k in variants.FEATURES for k in keys)
                    and set(keys) == set(self.job["requested"])
                ):
                    return dict(self.job)
                raise ValueError("Finish or cancel the current conversion first.")
            result, base, work = self._plan(ident, requested, littlebit_percent)
            result["job_id"] = uuid.uuid4().hex
            result["requested_percent"] = littlebit_percent
            result["requested"] = ["littlebit"] if requested is None else requested
            if work is None or work[0] is None:
                if work:
                    result["output"] = variants.publish(
                        self.owner,
                        base,
                        result["features"],
                        work[1],
                        None if base.littlebit else result["littlebit_percent"],
                    )
                    self.owner.settings.inherit_generation(ident, result["output"])
                self.job = dict(result, status="done", stage="Ready")
                return dict(self.job)
            self.cancelled.clear()
            self.job = dict(result, status="running", stage="Preparing weights", processed=0, total=0)
            self.thread = threading.Thread(target=self._run, args=(base, *work), daemon=True)
            self.thread.start()
            return dict(self.job)

    def _conversion_plan(self, ident):
        from . import formats, variants

        self.owner.refresh_library()
        model = self.owner.library.get(ident) if isinstance(ident, str) else None
        if model is None:
            raise ValueError("Select a model in this library.")
        stamp = variants.fingerprint(model)
        return model, stamp, formats.options(model, self.owner.directory)

    def conversion_options(self, ident):
        with self.owner._library_lock:
            return self._conversion_plan(ident)[2]

    def convert(self, ident, target, precision):
        with self.lock, self.owner._library_lock:
            if self.owner.closing.is_set() or self.job["status"] == "running":
                raise ValueError("Finish or cancel the current job first.")
            model, stamp, plan = self._conversion_plan(ident)
            if (not isinstance(target, str) or not isinstance(precision, str)
                    or target not in plan["choices"] or precision not in plan["choices"][target]):
                raise ValueError("Choose a compatible format and precision.")
            size = plan["choices"][target][precision]
            if plan["free"] < size["required"]:
                raise ValueError("Not enough free space for this conversion. The original model is unchanged.")
            run = uuid.uuid4().hex
            label = re.sub(r"[^\w.-]+", "-", model.name.split("/")[-1]).strip(".-")[:48] or "model"
            dest = self.owner.directory / "Converted" / f"{label}-{target}-{precision}-{run[:8]}"
            if dest.resolve() != dest:
                raise ValueError("Converted models must stay inside the primary library.")
            self.cancelled.clear()
            self.job = dict(job_id=run, model=ident, converting=True, format=target, precision=precision,
                            added=[], already=[], reused=False, status="running", estimated_bytes=size["bytes"],
                            stage="Preparing conversion", processed=0, total=0)
            self._lines.clear()
            self._cursor = 0
            self._log(f"Converting {model.name} · {plan['source']} → {target} · {precision}")
            self.thread = threading.Thread(target=self._convert_format,
                                           args=(model, stamp, dest, plan["native"]), daemon=True)
            self.thread.start()
            return dict(self.job)

    def _convert_format(self, model, stamp, dest, native):
        from . import variants
        from .web import discover

        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".convert-", dir=dest.parent, ignore_cleanup_errors=True) as tmp:
                folder = Path(tmp) / dest.name
                folder.mkdir()
                self._run_worker([sys.executable, "-u", "-m", "littlebit_runtime.formats", str(model.path),
                                  str(folder), self.job["format"], self.job["precision"],
                                  "native" if native else "shared"], "Conversion")
                if self.job["format"] == "gguf":
                    (folder / "model.gguf").rename(folder / (dest.name + ".gguf"))
                found = list(discover(tmp, self.owner.native_backend).values())
                if len(found) != 1 or not found[0].available or not found[0].architecture:
                    raise ValueError("Could not verify the converted model in the local library.")
                path = dest / found[0].path.relative_to(folder)
                size = sum(p.stat().st_size for p in folder.iterdir() if p.is_file())
                with self.lock, self.owner._library_lock:
                    if self.cancelled.is_set() or self.owner.closing.is_set():
                        raise ValueError("Cancelled")
                    self.owner.refresh_library()
                    if self.owner.library.get(model.id) != model or variants.fingerprint(model) != stamp:
                        raise ValueError("The selected model changed during conversion.")
                    if dest.resolve() != dest or dest.exists():
                        raise ValueError("Invalid conversion destination.")
                    folder.rename(dest)
                    try:
                        self.owner.refresh_library()
                        output = next(m.id for m in self.owner.library.values() if m.path == path and not m.source_id)
                        self.owner.settings.inherit_generation(model.id, output)
                    except Exception:
                        dest.rename(folder)
                        self.owner.refresh_library()
                        raise
                    self.job.update(status="done", output=output, stage="Ready", size=size)
                    self._log(f"Completed · saved {dest.name}")
        except Exception as exc:
            with self.lock:
                self.job.update(dict(status="cancelled") if self.cancelled.is_set()
                                else dict(status="error", error=str(exc)))
                self._log("Conversion cancelled." if self.cancelled.is_set() else f"Error: {exc}")

    def retrain(self, ident, epochs):
        from . import modes, retrain, variants

        if type(epochs) is not int or not 1 <= epochs <= retrain.MAX_EPOCHS:
            raise ValueError(f"Epochs must be a whole number from 1 to {retrain.MAX_EPOCHS}.")
        with self.lock, self.owner._library_lock:
            if self.owner.closing.is_set() or self.job["status"] == "running":
                raise ValueError("Finish or cancel the current job first.")
            self.owner.refresh_library()
            model = self.owner.library.get(ident) if isinstance(ident, str) else None
            if model is None:
                raise ValueError("Select a model in this library.")
            reason = retrain.unavailable(model)
            if reason:
                raise ValueError(reason)
            plan = modes.validate_load(model, {}, False)
            base = self.owner.library[model.source_id] if model.source_id else model
            stamp = variants.fingerprint(base)
            run = uuid.uuid4().hex
            dest = variants.tuning_path(self.owner.directory, run)
            scheduler = self.owner.scheduler
            with scheduler.changed:
                if scheduler.pinned:
                    raise ValueError("Unload Local server models before retraining.")
                if scheduler.running or scheduler.waiting or any(slot.lock.locked() for slot in scheduler.chat):
                    raise ValueError("Finish chat requests and model loads before retraining.")
                for slot in scheduler.chat:
                    slot.stop()
                self.owner.pool.reserve_training()
            self.cancelled.clear()
            self.job = dict(job_id=run, model=ident, features=variants.features(model),
                            littlebit_percent=model.littlebit_percent, retraining=True, epochs=epochs,
                            added=[], already=[], reused=False, status="running",
                            stage="Preparing 30 training examples", processed=0, total=30 * epochs)
            self._lines.clear()
            self._cursor = 0
            self._log(f"Retraining {model.name} · {model.backend}")
            self._log(f"Epochs {epochs} · Decoder passes {plan.passes} · Latent steps {plan.latent_steps}")
            self._log(self.job["stage"])
            self.thread = threading.Thread(target=self._train, args=(model, base, stamp, plan, dest), daemon=True)
            try:
                self.thread.start()
            except Exception:
                self.owner.pool.finish_training()
                self.job = {"status": "idle"}
                raise
            return dict(self.job)

    def _train(self, model, base, stamp, plan, dest):
        from . import variants
        from .retrain import read_patch

        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".training-", dir=dest.parent, ignore_cleanup_errors=True) as tmp:
                out = Path(tmp) / "rows.safetensors"
                command = [sys.executable, "-u", "-m", "littlebit_runtime.retrain", str(model.path),
                           str(out), model.backend, str(self.job["epochs"]), *plan.args()]
                if model.overlay:
                    command += ["--overlay", str(model.overlay)]
                if model.retrained:
                    command += ["--previous", str(model.retrained)]
                self._run_worker(command, "Retraining")
                read_patch(out, 2**31)
                with self.lock, self.owner._library_lock:
                    if self.cancelled.is_set() or self.owner.closing.is_set():
                        raise ValueError("Cancelled")
                    self.owner.refresh_library()
                    if self.owner.library.get(model.id) != model or variants.fingerprint(base) != stamp:
                        raise ValueError("The selected model changed during retraining.")
                    if dest.parent.resolve() != dest.parent:
                        raise ValueError("Invalid retraining destination.")
                    os.link(out, dest)
                    try:
                        key = variants.publish(self.owner, base, self.job["features"], stamp,
                                               model.littlebit_percent, run=self.job["job_id"],
                                               epochs=model.epochs + self.job["epochs"])
                    except Exception:
                        dest.unlink(missing_ok=True)
                        raise
                    self.owner.settings.inherit_generation(model.id, key)
                    self.owner.pool.finish_training()
                    self.job.update(status="done", output=key, stage="Ready", size=dest.stat().st_size)
                    self._log(f"Completed · saved {self.owner.library[key].name}")
        except Exception as exc:
            with self.lock:
                self.owner.pool.finish_training()
                self.job.update(dict(status="cancelled") if self.cancelled.is_set()
                                else dict(status="error", error=str(exc)))
                self._log("Retraining cancelled." if self.cancelled.is_set() else f"Error: {exc}")

    def _run(self, model, action, fingerprint, dest, filename):
        from . import variants
        from .ssd import metadata

        overlay = action == "overlay"
        percent = self.job["littlebit_percent"]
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

                    validate(out, out.stem)
                    current = variants.fingerprint(model)
                else:
                    if not metadata(out)["littlebit"]:
                        raise ValueError("The conversion produced no packed factors.")
                    current = _fingerprint(model.path, action)
                    (staging / ".lmengine-pack.json").write_text(
                        json.dumps({"source": fingerprint, "name": filename, "littlebit_percent": percent})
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
                        else variants.publish(self.owner, base, target, stamp, percent if overlay else None)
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
        if self.job["littlebit_percent"] is not None:
            command.extend(["--littlebit-percent", str(self.job["littlebit_percent"])])
        self._run_worker(command, "LittleBit conversion")

    def _run_worker(self, command, label):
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
                            if self.job.get("retraining"):
                                self._log(f"Step {event['processed']}/{event['total']} · {event['stage']}")
                            elif self.job.get("converting"):
                                count = f" · {event['processed']}/{event['total']}" if event["total"] else ""
                                self._log(event["stage"] + count)
                    elif line.strip():
                        diagnostics.append(line.strip()[-300:])
                        with self.lock:
                            if self.job.get("retraining") or self.job.get("converting"):
                                self._log(line)
                if process.wait():
                    raise ValueError(label + " failed. " + " ".join(diagnostics))
        finally:
            with self.lock:
                self.process = None

    def cancel(self, job_id=None):
        with self.lock:
            if job_id is not None and job_id != self.job.get("job_id"):
                raise ValueError("That conversion is no longer active.")
            if self.job["status"] == "running":
                if (self.job.get("retraining") or self.job.get("converting")) and not self.cancelled.is_set():
                    self._log("Cancellation requested…")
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


def initialize_gguf(source, output, progress, percent=None):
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
        targets = gguf_targets(reader, percent)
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


def initialize_hf(source, output, progress, percent=None):
    import torch

    sys.path.insert(0, str(ROOT / "llama.cpp"))
    from conversion import ModelBase, ModelType, get_model_architecture, get_model_class
    from conversion.base import gguf

    params = ModelBase.load_hparams(source, is_mistral_format=False)
    upstream = get_model_class(get_model_architecture(params, ModelType.TEXT))
    if gguf.MODEL_ARCH_NAMES[upstream.model_arch] not in DENSE:
        raise ValueError("No compatible packed conversion for this decoder.")
    depth = params.get("num_hidden_layers", params.get("n_layer", 0))
    if percent and not depth:
        raise ValueError("Cannot determine the layer count for custom coverage.")
    layers = middle_layers(depth, percent)
    total = len(layers) * (7 if percent else 1) if layers else depth * 7

    def selected(name):
        if not PROJECTION.fullmatch(name):
            return False
        if layers is None:
            return True
        return int(name.split(".")[1]) in layers and (percent is not None or name.endswith(".ffn_up.weight"))

    class Initialize(upstream):
        model_arch = upstream.model_arch
        processed = 0

        def modify_tensors(self, data_torch, name, bid):
            # The upstream converter must perform the Q/K permutation first.
            for target, matrix in super().modify_tensors(data_torch, name, bid):
                if selected(target):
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
    parser.add_argument("--littlebit-percent", type=int)
    args = parser.parse_args()
    percent = args.littlebit_percent
    if percent is not None and (args.action == "export" or not 1 <= percent <= 100):
        parser.error("Choose 1–100 percent for initialization or overlay conversion.")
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

            convert_overlay(args.source, args.output, _progress, percent)
            return
        if args.source.is_file() and args.action == "initialize":
            initialize_gguf(args.source, args.output, _progress, percent)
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
                initialize_hf(args.source, args.output, _progress, percent)
        finally:
            if descriptor is None:
                del AutoTokenizer.from_pretrained
            else:
                AutoTokenizer.from_pretrained = descriptor


if __name__ == "__main__":
    main()
