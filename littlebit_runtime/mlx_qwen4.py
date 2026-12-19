"""Text-only Qwen4 decoder for a local MLX-VLM checkpoint."""

import json
import tempfile
from pathlib import Path

import mlx.core as mx


def load_text(path, config):
    from mlx_vlm.models.qwen4_exp.ple_storage import (
        PLE_MARKER,
        QuantizedMMapNGramEmbedding,
        build_quantized_ple_manifest,
    )
    from mlx_vlm.utils import load_model

    from .model_discovery import complete_weights

    reason = complete_weights(path, allow_unindexed=True, external=True)
    if reason:
        raise ValueError(reason)
    if config.get("text_config", {}).get("ple_storage") or (path / "offload_index.json").exists():
        raise ValueError("Choose a complete local Qwen4 checkpoint with embedded PLE tables.")
    # Keep vision and the many GiB of rarely touched n-gram rows out of Metal.
    lm = load_model(path, lazy=True, trust_remote_code=False).language_model
    index = path / "model.safetensors.index.json"
    if index.is_file() and config.get("quantization"):
        keys = json.loads(index.read_text())["weight_map"]
        tables = {key.split(PLE_MARKER)[0] for key in keys if PLE_MARKER in key}
        if len(tables) == 1:
            layers = [layer for layer in lm.model.layers if getattr(layer, "ple", None) is not None]
            if len(layers) != 1:
                raise ValueError("Inconsistent Qwen4 PLE layer metadata.")
            with tempfile.TemporaryDirectory() as tmp:
                manifest = Path(tmp) / "rows.json"
                build_quantized_ple_manifest(path, manifest)
                rows = QuantizedMMapNGramEmbedding(manifest, cache_rows=4096)
                layers[0].ple.ple_embedding.ngram_embedding = rows
    return lm


def hidden(model, ids, cache, embeddings):
    # Qwen4 has hybrid attention, delta-state caches and token-indexed PLE.
    # Repeated passes keep the original token IDs for PLE. A continuous
    # position uses the boundary ID for PLE only, with no text embedding.
    offset = cache[model.model.fa_idx].offset if cache else 0
    positions = mx.arange(ids.shape[1])[None, :] + offset
    return model.model(ids, inputs_embeds=embeddings, cache=cache, position_ids=positions)
