"""Local, immutable recipes. Only the primary library can publish variants.

A recipe names a discovered physical model, never an arbitrary filesystem
path. A changed checkpoint invalidates its recipes. Decoder passes share the
original weights. MLX overlays store only the compressed projections.
"""

import hashlib
import json
import os
import re
import tempfile
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from . import modes

FEATURES = ("loop", "coconut", "littlebit")
PASSES = {"off": (), "loop": ("loop",), "coconut": ("coconut",), "both": ("loop", "coconut")}


@lru_cache(maxsize=256)
def _contains_factors(path, inode, size, mtime_ns):
    """Detect unlabelled LittleBit checkpoints without deserializing weights."""
    from safetensors import SafetensorError, safe_open

    from .checkpoint import _COMPONENTS, Checkpoint

    try:
        if path.suffix == ".json":
            index = json.loads(path.read_text())
            if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
                return False
            keys = index["weight_map"].keys()
        else:
            with safe_open(path, framework="numpy") as reader:
                keys = set(reader.keys())
        for key in keys:
            if key.endswith(".u1"):
                prefix = key[:-3]
                fields = {f for f in _COMPONENTS if f"{prefix}.{f}" in keys}
                Checkpoint._validate_fields(prefix, fields)
                return prefix + ".weight" not in keys
    except (OSError, ValueError, SafetensorError, RecursionError):
        return False
    return False


def has_factors(folder):
    for name in ("model.safetensors.index.json", "model.safetensors", "pytorch_model.bin.index.json"):
        path = folder / name
        if path.is_file() and not path.is_symlink():
            try:
                stat = path.stat()
            except OSError:
                return False
            return _contains_factors(path, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return False


def features(model):
    enabled = set(PASSES[model.variant_mode or "off"])
    if model.littlebit:
        enabled.add("littlebit")
    if model.backend.startswith("coconut-"):
        enabled.add("coconut")
    if model.architecture == "ouro" and model.backend.startswith("torch-"):
        enabled.add("loop")
    return [key for key in FEATURES if key in enabled]


def select(model, requested):
    if not isinstance(requested, list) or not requested or any(key not in FEATURES for key in requested):
        raise ValueError("Select one or more of Loop, Coconut and LittleBit.")
    if not model.available:
        raise ValueError(model.reason or "Model unavailable.")
    present = features(model)
    added = [k for k in FEATURES if k in requested and k not in present]
    already = [k for k in present if k in requested]
    target = [k for k in FEATURES if k in present or k in added]
    if added and any(k in target for k in ("loop", "coconut")):
        reason = modes.unsupported_reason(model)
        if reason:
            raise ValueError(reason)
    return dict(added=added, already=already, features=target)


def base_name(model):
    name = model.name.rsplit("/", 1)[-1]
    if model.overlay and model.littlebit_percent:
        name = name.removesuffix(level_suffix(model.littlebit_percent))
    if model.id.startswith("gguf/") and name.endswith(" · " + model.path.stem):
        name = model.path.stem
    if " · " in name and not model.id.startswith("gguf/"):
        repo, quant = name.rsplit(" · ", 1)
        if repo.lower().endswith(quant.lower()):
            name = repo
    for key in reversed(features(model)):
        name = re.sub(rf"-{key}(?:-experimental)?$", "", name, flags=re.I)
    return name or model.name


def fingerprint(model):
    from .packing import _fingerprint

    digest = hashlib.sha256(_fingerprint(model.path, "variant").encode())
    digest.update(model.id.encode())
    if model.path.is_file() and re.search(r"-00001-of-\d{5}\.gguf$", model.path.name):
        prefix, total = model.path.name[:-5].rsplit("-00001-of-", 1)
        for i in range(2, int(total) + 1):
            shard = model.path.with_name(f"{prefix}-{i:05}-of-{total}.gguf")
            digest.update(_fingerprint(shard, "variant").encode())
    return digest.hexdigest()


def directory(root):
    path = root / ".lmengine-variants"
    if path.is_symlink() or path.resolve() != path:
        raise ValueError("Variant storage must be inside the primary library.")
    return path


def level_suffix(percent):
    if percent is None:
        return ""
    if type(percent) is not int or not 1 <= percent <= 100:
        raise ValueError("Invalid LittleBit coverage.")
    return f"-{percent}pct"


def overlay_path(root, stamp, percent=None):
    return directory(root) / f"{stamp}{level_suffix(percent)}.safetensors"


def tuning_path(root, run):
    if not isinstance(run, str) or not re.fullmatch(r"[a-f0-9]{32}", run):
        raise ValueError("Invalid retraining identifier.")
    return directory(root) / f"retrain-{run}.safetensors"


def _recipe(root, base, stamp, target, percent=None, run=None, epochs=0):
    from .packing import _fingerprint

    mode = next(
        key for key, flags in PASSES.items() if list(flags) == [k for k in target if k != "littlebit"]
    )
    overlay = None
    if "littlebit" in target and not base.littlebit:
        from .overlays import supported, validate

        if not supported(base):
            raise ValueError("Missing packed weights.")
        overlay = overlay_path(root, stamp, percent)
        validate(overlay, overlay.stem)
    elif percent is not None:
        raise ValueError("Coverage requires an original LittleBit source.")
    suffix = "-".join(target) + level_suffix(percent)
    tuning = None
    if run is not None:
        if type(epochs) is not int or epochs < 1:
            raise ValueError("Invalid epoch count.")
        tuning = tuning_path(root, run)
        suffix += f"-retrained-{epochs}ep-{run[:8]}"
    elif epochs:
        raise ValueError("Missing retraining identifier.")
    label = base_name(base) + "-" + suffix
    kind = base.id.split("/", 1)[0]
    ident = f"{kind}/.variants/{stamp[:20]}/{label}"
    record = dict(version=1, model=base.id, stamp=stamp, features=target)
    if overlay:
        record["overlay"] = _fingerprint(overlay, "overlay")
        if percent is not None:
            record["littlebit_percent"] = percent
    item = replace(
        base,
        id=ident,
        name=label,
        source_id=base.id,
        variant_mode=mode,
        littlebit=base.littlebit or bool(overlay),
        overlay=overlay,
        littlebit_percent=percent,
        retrained=tuning,
        epochs=epochs,
    )
    if tuning:
        from .retrain import MAX_PATCH, unavailable

        if unavailable(item) or not 0 < tuning.stat().st_size <= MAX_PATCH:
            raise ValueError("Unsupported retrained variant.")
        record.update(run=run, epochs=epochs, tuning=_fingerprint(tuning, "retrain"))
    path = directory(root) / f"{stamp}-{suffix}.json"
    return path, record, item


def publish(owner, base, target, stamp, percent=None, *, run=None, epochs=0):
    if fingerprint(base) != stamp:
        raise ValueError("Source changed during creation. Refresh the model library.")
    path, record, item = _recipe(owner.directory, base, stamp, target, percent, run, epochs)
    modes.validate_load(item, {}, False)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, prefix=".staging-") as out:
        tmp = Path(out.name)
        try:
            json.dump(record, out)
            out.close()
            try:
                os.link(tmp, path)
            except FileExistsError:
                if path.is_symlink() or json.loads(path.read_text()) != record:
                    raise ValueError("Conflicting variant manifest. No files were replaced.")
        finally:
            tmp.unlink(missing_ok=True)
    owner.refresh_library()
    if owner.library.get(item.id) != item:
        raise ValueError("Variant could not be indexed. Check the model folder.")
    return item.id


def restore(root, library):
    """Validate all references against this scan, excluding chains and symlinks."""
    folder = root / ".lmengine-variants"
    if not folder.is_dir() or folder.is_symlink():
        return library
    stamps = {}
    for path in sorted(folder.glob("*.json")):
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
                continue
            record = json.loads(path.read_text())
            base = library[record["model"]]
            if base.source_id or not base.available:
                continue
            if base.id not in stamps:
                stamps[base.id] = fingerprint(base)
            stamp = stamps[base.id]
            target = select(base, record["features"])["features"]
            if target == features(base) and not record.get("run"):
                continue
            expected, content, item = _recipe(
                root, base, stamp, target, record.get("littlebit_percent"),
                record.get("run"), record.get("epochs", 0),
            )
            if path == expected and content == record and item.id not in library:
                modes.validate_load(item, {}, False)
                library[item.id] = item
        except (ValueError, TypeError, KeyError, OSError, RuntimeError, RecursionError):
            continue
    return library
