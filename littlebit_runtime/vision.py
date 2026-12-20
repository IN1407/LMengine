"""Use MLX-VLM's native image processing and server for local vision checkpoints."""

from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import sys
import tempfile


@lru_cache(maxsize=256)
def _configured(path, mtime):
    try:
        config = json.loads(path.read_text())
        return bool(config.get("vision_config")) and config.get("model_type") not in ("qwen4_moe_text", "qwen4_exp_text")
    except (OSError, ValueError):
        return False


def available(model):
    if (model.backend != "mlx" or model.variant_mode not in (None, "off")
            or model.overlay or model.littlebit or not importlib.util.find_spec("mlx_vlm")):
        return False
    config = model.path / "config.json"
    return config.is_file() and _configured(config, config.stat().st_mtime_ns)


def main():
    # Run the installed server with a local checkpoint and report its loaded
    # parameter size through the same protocol as LMengine's text workers.
    from mlx_vlm.server import generation
    from mlx_vlm.server.cli import main as serve
    from mlx.utils import tree_flatten

    original = generation.load

    def load(*args, **kwargs):
        path = Path(args[0])
        config = json.loads((path / "config.json").read_text())
        qwen4 = config.get("model_type", "").startswith("qwen4")
        if qwen4:
            kwargs["lazy"] = True
        model, processor = original(*args, **kwargs)
        if qwen4:
            from mlx_vlm.models.qwen4_exp.ple_storage import (
                PLE_MARKER, QuantizedMMapNGramEmbedding, build_quantized_ple_manifest,
            )
            index = path / "model.safetensors.index.json"
            if index.is_file() and config.get("quantization"):
                tensors = json.loads(index.read_text()).get("weight_map", {})
                if any(PLE_MARKER in name for name in tensors):
                    layers = [layer for layer in model.language_model.model.layers if getattr(layer, "ple", None) is not None]
                    if len(layers) != 1:
                        raise ValueError("Inconsistent Qwen4 PLE layer metadata.")
                    with tempfile.TemporaryDirectory() as tmp:
                        manifest = Path(tmp) / "rows.json"
                        build_quantized_ple_manifest(path, manifest)
                        layers[0].ple.ple_embedding.ngram_embedding = QuantizedMMapNGramEmbedding(manifest, cache_rows=4096)
            from .mlx_backend import materialize_weights
            materialize_weights(model)
        arrays = {id(a): a for _, a in tree_flatten(model.parameters())}
        size = sum(a.nbytes for a in arrays.values())
        print(f"littlebit_model_bytes={size}", file=sys.stderr, flush=True)
        return model, processor

    generation.load = load
    serve()


if __name__ == "__main__":
    main()
