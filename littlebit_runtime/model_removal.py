"""Preview and remove only the files owned by a selected library entry."""

import hashlib
import json
import re
import stat
import tempfile
from contextlib import suppress
from pathlib import Path

from . import variants
from .scheduler import SchedulingError

# Extra files in a checkpoint folder can belong to the user or another model.
# Never recursively delete a library folder, or accept paths from a client.
CHECKPOINT_FILES = {
    "config.json",
    "generation_config.json",
    "littlebit_config.json",
    "coconut_config.json",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "model_state.pt",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "added_tokens.json",
    "merges.txt",
    "vocab.json",
    "vocab.txt",
    "quantize_config.json",
}
WEIGHTS = re.compile(r"(?:model(?:-\d+-of-\d+)?\.safetensors|pytorch_model(?:-\d+-of-\d+)?\.bin)")
SPLIT = re.compile(r"(.+)-\d{5}-of-(\d{5})\.gguf")


def _physical_files(root, model):
    path = model.path
    if not path.is_relative_to(root):
        raise ValueError("Added folders are read-only. Use Folders to remove the folder from this library.")
    if path.resolve(strict=True) != path:
        raise ValueError("Linked model files cannot be deleted.")
    if path.is_dir():
        files = {p for p in path.iterdir() if p.name in CHECKPOINT_FILES or WEIGHTS.fullmatch(p.name)}
        for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            index = path / name
            if index not in files or index.is_symlink():
                continue
            try:
                mapping = json.loads(index.read_text()).get("weight_map")
            except (ValueError, AttributeError):
                continue
            if isinstance(mapping, dict):
                for shard in mapping.values():
                    if (
                        isinstance(shard, str)
                        and Path(shard).name == shard
                        and not shard.startswith(".")
                        and shard.endswith((".safetensors", ".bin"))
                        and (path / shard).exists()
                    ):
                        files.add(path / shard)
        folder = path
    else:
        folder = path.parent
        split = SPLIT.fullmatch(path.name)
        files = {path}
        if split:
            files = {
                p
                for p in folder.iterdir()
                if (match := SPLIT.fullmatch(p.name)) and match.groups() == split.groups()
            }
        manifest = folder / ".lmengine-pack.json"
        if folder.parent == root / "LittleBit" and manifest.is_file() and not manifest.is_symlink():
            record = json.loads(manifest.read_text())
            if isinstance(record, dict) and record.get("name") == path.name:
                files.add(manifest)
    # Hub GGUFs keep their repository subfolders. Single safetensors
    # downloads are renamed to model.safetensors during installation.
    for parent in (folder, *folder.parents):
        if not parent.is_relative_to(root / "hf"):
            break
        hub = parent / ".lmengine-hub.json"
        if not hub.is_file() or hub.is_symlink():
            continue
        manifest = json.loads(hub.read_text())
        names = manifest.get("files") if isinstance(manifest, dict) else None
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            break
        if path.is_dir():
            weight_count = sum(name.endswith(".safetensors") for name in names)
            matched = {
                parent
                / ("model.safetensors" if weight_count == 1 and n.endswith(".safetensors") else Path(n).name)
                for n in names
            }
        else:
            matched = {parent / n for n in names}
        if matched <= files:
            files.add(hub)
        break
    return files


def _owned_files(engine, model, affected):
    root, library = engine.directory, engine.library
    files = set() if model.source_id else _physical_files(root, model)
    retained = {m.overlay for m in library.values() if m.id not in affected and m.overlay}
    for item in affected.values():
        if not item.source_id:
            continue
        base = library[item.source_id]
        recipe, record, expected = variants._recipe(
            root, base, variants.fingerprint(base), variants.features(item), item.littlebit_percent,
            item.retrained.stem.removeprefix("retrain-") if item.retrained else None, item.epochs,
        )
        if recipe.is_symlink() or expected != item or json.loads(recipe.read_text()) != record:
            raise ValueError("The variant changed. Refresh the library and try again.")
        files.add(recipe)
        if item.retrained:
            files.add(item.retrained)
        if item.overlay and item.overlay not in retained:
            files.add(item.overlay)
    return sorted(files)


def _identity(root, path):
    if not path.is_relative_to(root) or path.resolve(strict=True) != path:
        raise ValueError("Only local files in the primary library can be deleted.")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("The model includes a link or a non-file entry. No files were deleted.")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _remove_files(root, entries):
    # Move all selected files out of the scanner's view before unlinking
    # anything. A move failure rolls back files already staged.
    stage = Path(tempfile.mkdtemp(dir=root, prefix=".removing-"))
    moved = []
    try:
        for path, identity in entries.items():
            if _identity(root, path) != identity:
                raise ValueError("The model files changed. Review the deletion again.")
            temp = stage / str(len(moved))
            path.rename(temp)
            moved.append((temp, path))
    except Exception:
        for temp, path in reversed(moved):
            if not path.exists() and not path.is_symlink():
                temp.rename(path)
        with suppress(OSError):
            stage.rmdir()
        raise
    for temp, _ in moved:
        temp.unlink()
    stage.rmdir()
    # Empty generated directories would prevent re-downloading or repacking.
    folders = {p.parent for p in entries}
    for marker in entries:
        if marker.name == ".lmengine-hub.json":
            for path in entries:
                folders.update(p for p in path.parents if p.is_relative_to(marker.parent))
    for folder in sorted(folders, key=lambda p: len(p.parts), reverse=True):
        if folder != root and folder != root / ".lmengine-variants":
            with suppress(OSError):
                folder.rmdir()


def _check_idle(engine, affected):
    scheduler = engine.scheduler
    if engine.packing.job.get("status") == "running":
        raise SchedulingError("Finish or cancel model creation before deleting a model.", 409)
    for slot in scheduler.chat:
        if slot.lock.locked() and slot not in scheduler.running:
            raise SchedulingError("Finish the current load or eject operation first.", 409)
        if slot.worker and slot.worker.model.id in affected:
            raise SchedulingError(f"Eject {slot.worker.model.name} from Chat before deleting it.", 409)
    for slot in scheduler.pinned:
        if slot.model.id in affected:
            raise SchedulingError(f"Unload {slot.model.name} in Local server before deleting it.", 409)
    if any(r.model_id in affected for r in scheduler.waiting) or any(
        r.model_id in affected for batch in scheduler.running.values() for r in batch
    ):
        raise SchedulingError("Finish or cancel requests for this model before deleting it.", 409)


def remove_model(engine, body):
    """Recompute the preview under the publication and load locks on confirmation."""
    action, ident = body.get("action"), body.get("model")
    if action not in ("preview", "delete") or not isinstance(ident, str) or not ident:
        raise ValueError("Select a model and review the deletion first.")
    with engine.packing.lock, engine._library_lock:
        if engine.closing.is_set():
            raise SchedulingError("The library is closing.", 409)
        engine.refresh_library()
        model = engine.library.get(ident)
        if not model:
            raise ValueError("This model is no longer in the library.")
        affected = {ident: model}
        affected.update((m.id, m) for m in engine.library.values() if m.source_id == ident)
        root = engine.directory
        entries = {p: _identity(root, p) for p in _owned_files(engine, model, affected)}
        if not entries:
            raise ValueError("No model files were found for this selection.")
        files = [p.relative_to(root).as_posix() for p in entries]
        snapshot = [list(affected), files, list(entries.values())]
        token = hashlib.sha256(json.dumps(snapshot).encode()).hexdigest()
        with engine.scheduler.changed:
            _check_idle(engine, affected)
            if action == "preview":
                return dict(
                    model=ident,
                    name=model.name,
                    variant=bool(model.source_id),
                    dependents=[m.name for m in affected.values() if m.id != ident],
                    files=files,
                    size=sum(i[2] for i in entries.values()),
                    confirmation=token,
                )
            if body.get("confirmation") != token:
                raise SchedulingError("The selection changed. Review the deletion again.", 409)
            try:
                _remove_files(root, entries)
            finally:
                engine.refresh_library()
            return {"deleted": list(affected), "source_id": model.source_id}
