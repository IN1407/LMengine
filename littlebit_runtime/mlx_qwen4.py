"""Qwen4 weight mapping shared by MLX text and vision workers."""

import errno
import json
import os
import tempfile
from pathlib import Path

import mlx.core as mx


def _reserve_ple_files(count):
    # NumPy keeps one descriptor per mapped tensor, even for ranges in
    # the same file. macOS Desktop launchers can inherit a soft limit of
    # 256. Leave space for the model files, sockets and temporary files.
    if os.name != "posix":
        return
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = count + 128
    if hard != resource.RLIM_INFINITY:
        target = min(target, hard)
    if soft != resource.RLIM_INFINITY and soft < target:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except (OSError, ValueError):
            # The existing limit may still suffice. Report an actual EMFILE below.
            pass


def install_ple(lm, path, config):
    """Map quantized n-gram rows on demand before evaluating MLX weights."""
    index = path / "model.safetensors.index.json"
    if not index.is_file() or not config.get("quantization"):
        return
    from mlx_vlm.models.qwen4_exp.ple_storage import (
        PLE_MARKER,
        QuantizedMMapNGramEmbedding,
        build_quantized_ple_manifest,
    )

    tensors = [name for name in json.loads(index.read_text())["weight_map"] if PLE_MARKER in name]
    if not tensors:
        return
    layers = [layer for layer in lm.model.layers if getattr(layer, "ple", None) is not None]
    if len(layers) != 1 or len({name.partition(PLE_MARKER)[0] for name in tensors}) != 1:
        raise ValueError("Inconsistent Qwen4 PLE layer metadata.")
    _reserve_ple_files(len(tensors))
    try:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "rows.json"
            build_quantized_ple_manifest(path, manifest)
            layers[0].ple.ple_embedding.ngram_embedding = QuantizedMMapNGramEmbedding(manifest, cache_rows=4096)
    except OSError as exc:
        if exc.errno != errno.EMFILE:
            raise
        raise ValueError(
            f"Qwen4 needs {len(tensors)} memory mappings plus worker files. "
            "The worker reached its open-file limit."
        ) from exc


def load_text(path, config):
    from mlx_vlm.utils import load_model

    from .model_discovery import complete_weights

    reason = complete_weights(path, allow_unindexed=True, external=True)
    if reason:
        raise ValueError(reason)
    if config.get("text_config", {}).get("ple_storage") or (path / "offload_index.json").exists():
        raise ValueError("Choose a complete local Qwen4 checkpoint with embedded PLE tables.")
    # Keep vision and the many GiB of rarely touched n-gram rows out of Metal.
    lm = load_model(path, lazy=True, trust_remote_code=False).language_model
    install_ple(lm, path, config)
    return lm


def hidden(model, ids, cache, embeddings):
    # Qwen4 has hybrid attention, delta-state caches and token-indexed PLE.
    # Repeated passes keep the original token IDs for PLE. A continuous
    # position uses the boundary ID for PLE only, with no text embedding.
    offset = cache[model.model.fa_idx].offset if cache else 0
    positions = mx.arange(ids.shape[1])[None, :] + offset
    return model.model(ids, inputs_embeds=embeddings, cache=cache, position_ids=positions)
