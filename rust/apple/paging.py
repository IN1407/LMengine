"""MLX view of a Rust-managed expert pool backed by validated safetensors."""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.utils import load_tokenizer

from littlebit_runtime.checkpoint import _SafeShard
from littlebit_runtime.mlx_backend import materialize_weights
from littlebit_runtime.mlx_qwen4 import load_text


class PagedExperts(nn.Module):
    def __init__(self, ext, module, k, budget, source):
        super().__init__()
        self.block = module
        self.k = k
        planes = []
        row_bytes = 0
        count = module.num_experts
        for name in ("gate_proj", "up_proj", "down_proj"):
            projection = getattr(module, name)
            if getattr(projection, "mode", None) != "affine" or "bias" in projection:
                raise ValueError("Expert paging requires bias-free affine projections")
            for field in ("weight", "scales", "biases"):
                tensor = getattr(projection, field)
                dtype, data = source(name + "." + field)
                supported = {"BF16": mx.bfloat16, "F16": mx.float16, "U32": mx.uint32}
                if (
                    supported.get(dtype) != tensor.dtype
                    or data.shape != tensor.shape
                    or len(data.shape) != 3
                    or data.shape[0] != count
                ):
                    raise ValueError(f"Unexpected expert layout for {name}.{field}")
                planes.append((projection, field, data, tensor.dtype))
                row_bytes += data[0].nbytes
        self.pool = ext.ExpertPool(count, k, row_bytes, budget)
        self.bytes = self.pool.capacity * row_bytes
        # The NumPy mappings must stay outside the MLX parameter tree.
        object.__setattr__(self, "_planes", planes)
        module.num_experts = self.pool.capacity
        for projection, field, data, dtype in planes:
            setattr(projection, field, mx.zeros((self.pool.capacity, *data.shape[1:]), dtype=dtype))

    def __call__(self, x, indices):
        if x.shape[0] != 1 or indices.shape != (1, x.shape[1], self.k):
            raise ValueError("Expected one unpadded sequence of expert routes")

        def apply(start, local, fetch, dest):
            if fetch:
                slots = mx.array(dest, dtype=mx.uint32)
                for projection, field, data, dtype in self._planes:
                    rows = mx.array(data[fetch])
                    if dtype == mx.bfloat16:
                        rows = rows.view(dtype)
                    getattr(projection, field)[slots] = rows
            ids = mx.array(local, dtype=indices.dtype).reshape(1, -1, self.k)
            result = self.block(x[:, start : start + ids.shape[1]], ids)
            # Resolve reads before the next dispatch reuses any of these slots.
            mx.eval(result)
            return result

        results = self.pool.run(indices.reshape(-1).tolist(), self.k, apply)
        return results[0] if len(results) == 1 else mx.concatenate(results, axis=1)


def load_paged(ext, directory, mib):
    config = json.loads((directory / "config.json").read_text())
    files = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {}

    def read(key):
        filename = Path(files[key])
        path = (directory / filename).resolve()
        if not path.is_relative_to(directory) or path.suffix != ".safetensors":
            raise ValueError("Expected expert tensors inside the model directory")
        if path not in shards:
            shards[path] = _SafeShard(path)
        shard = shards[path]
        return shard.dtype(key), shard.array(key)

    model = load_text(directory, config)
    budget = (mib << 20) // len(model.model.layers)
    for i, layer in enumerate(model.model.layers):
        prefix = f"language_model.model.layers.{i}.mlp.switch_mlp."
        layer.mlp.switch_mlp = PagedExperts(
            ext,
            layer.mlp.switch_mlp,
            layer.mlp.top_k,
            budget,
            lambda suffix, prefix=prefix: read(prefix + suffix),
        )
    # Materialize the dense parameters and the bounded buffers only.
    materialize_weights(model)
    tokenizer = load_tokenizer(
        directory,
        {"trust_remote_code": False, "local_files_only": True},
        eos_token_ids=config.get("eos_token_id"),
    )
    return model, tokenizer
