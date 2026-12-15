"""Inspect local checkpoint compatibility without loading weights or model code."""
from functools import lru_cache
import json
import re
from pathlib import Path


@lru_cache(maxsize=1)
def causal_model_types():
    try:
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
        return frozenset(MODEL_FOR_CAUSAL_LM_MAPPING_NAMES)
    except ImportError:
        return frozenset()


def checkpoint_reason(config, supported):
    kind = config.get("model_type")
    if config.get("quantization_config"):
        return "This quantization format needs its own loader. Use a compatible GGUF or MLX export."
    if not isinstance(kind, str) or kind not in supported:
        return f"No installed text generation loader for architecture {kind or 'unspecified'}. Use a supported export or install its adapter."
    return None


def complete_weights(path, allow_unindexed=False, *, external=False):
    """Return a diagnostic for missing weights or an incomplete HF shard index."""
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = path / name
        if not index.is_file():
            continue
        try:
            data = json.loads(index.read_text())
            mapping = data.get("weight_map") if isinstance(data, dict) else None
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError("Missing weight_map")
            files = set(mapping.values())
            if not all(isinstance(f, str) and not Path(f).is_absolute() and
                       ".." not in Path(f).parts and (path / f).is_file() and
                       (not external or (path / f).resolve().is_relative_to(path)) for f in files):
                return "Checkpoint shards are missing or the shard index contains invalid paths. Download the complete checkpoint."
        except (OSError, ValueError, TypeError, RuntimeError):
            return f"Invalid checkpoint shard index: {name}"
        return None
    if any((path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin", "model_state.pt")):
        return None
    if allow_unindexed:
        shards = list(path.glob("model-*.safetensors"))
        parts = [re.fullmatch(r"model-(\d{5})-of-(\d{5})\.safetensors", item.name) for item in shards]
        if parts and all(parts):
            total = int(parts[0][2])
            if len(parts) == total and all(int(p[2]) == total for p in parts) and {int(p[1]) for p in parts} == set(range(1, total + 1)):
                return None
    return "No complete model weights found. Copy the weights and shard index into this folder."
