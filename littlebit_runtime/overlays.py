"""Packed MLX and Transformers projection overlays. Leave routed expert banks and embeddings shared.

Read each matrix independently from safetensors. MLX affine groups may have
different bit widths even in the same checkpoint. Never unpack a whole model.
"""

import json
import re
from functools import lru_cache

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save_file

from . import modes
from .packing import factor_rank

PROJECTION = re.compile(
    r"(?:(?:transformer|model)\.h\.\d+\.(?:attn\.c_(?:attn|proj)|mlp\.c_(?:fc|proj))|"
    r"(?:language_model\.)?model\.(?:decoder\.)?layers\.\d+\."
    r"(?:fc[12]|self_attn\.(?:[qkvo]|out|qkv)_proj|mlp\.(?:shared_expert\.)?(?:gate|up|down|gate_up)_proj|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)))\.weight"
)
FIELDS = ("u", "v", "u1", "u2", "v1", "v2")


def supported(model):
    if model.backend == "mlx":
        allowed = model.architecture in modes.MLX_ARCHES
    elif model.backend.startswith("hf-"):
        allowed = model.architecture in modes.HF_ARCHES - {"llama", "qwen2", "qwen3"}
    else:
        allowed = model.architecture == "ouro" and model.backend.startswith("torch-")
    return allowed and any(model.path.glob("*.safetensors"))


def _matrices(source):
    config = json.loads((source / "config.json").read_text())
    quant = config.get("quantization") or {}
    if not isinstance(quant, dict):
        raise ValueError("Expected an MLX quantization configuration.")
    # Full attention and delta-state projection replacement destroyed short
    # answer quality on Qwen4. Retain those operators and compress the three
    # dense projections of every shared expert instead.
    shared_only = config.get("model_type") in modes.QWEN4
    files = {}
    for shard in sorted(source.glob("*.safetensors")):
        if shard.is_symlink():
            raise ValueError("Expected local weight shards.")
        with safe_open(shard, framework="numpy") as reader:
            for key in reader.keys():
                if key in files:
                    raise ValueError("Duplicate tensors across safetensors shards.")
                files[key] = shard
    for shard in sorted(set(files.values())):
        if shard.is_symlink():
            raise ValueError("Expected a local MLX shard.")
        with safe_open(shard, framework="numpy") as reader:
            keys = set(reader.keys())
            for key in sorted(keys):
                if not PROJECTION.fullmatch(key) or (shared_only and ".shared_expert." not in key):
                    continue
                name = key.removesuffix(".weight")
                tensor = reader.get_slice(key)
                rows, columns = tensor.get_shape()
                if name.startswith("transformer.h."):
                    rows, columns = columns, rows
                params = None
                if tensor.get_dtype() == "U32":
                    params = quant.get(name, quant)
                    if (
                        not isinstance(params, dict)
                        or params.get("mode", "affine") != "affine"
                        or params.get("bits") not in (2, 3, 4, 5, 6, 8)
                        or params.get("group_size") not in (32, 64, 128)
                        or not {name + ".scales", name + ".biases"} <= files.keys()
                    ):
                        raise ValueError(f"Expected affine MLX weights and scales together for {name}.")
                    columns = columns * 32 // params["bits"]
                    params = {**params, "scales": files[name + ".scales"], "biases": files[name + ".biases"]}
                elif tensor.get_dtype() not in ("BF16", "F16", "F32"):
                    raise ValueError(f"Unsupported MLX weight type for {name}.")
                yield shard, name, rows, columns, params


def estimate(source):
    size = peak = 0
    try:
        matrices = list(_matrices(source))
    except SafetensorError as exc:
        raise ValueError("Cannot read the safetensors header. Check for incomplete weight shards.") from exc
    for _, _, rows, columns, _ in matrices:
        rank = factor_rank(rows, columns)
        size += 2 * (
            4 * (rows * ((rank + 31) // 32) + rank * ((columns + 31) // 32) + rows + columns + 2 * rank)
            + 1024
        )
        peak = max(peak, rows * columns * 24)
    if not size:
        raise ValueError("No compatible attention or MLP projections found.")
    return size, peak + 2 * size


def convert(source, out, progress):
    import torch

    from .checkpoint import _pack_latent, _SafeShard
    from .packing import decompose

    matrices = list(_matrices(source))
    tensors = {}
    current = None

    def read_mlx(key, path):
        import mlx.core as mx

        data = reader if path == current else _SafeShard(path)
        array = mx.array(data.array(key))
        return array.view(mx.bfloat16) if data.dtype(key) == "BF16" else array

    for index, (shard, name, rows, columns, params) in enumerate(matrices, 1):
        if current != shard:
            reader = _SafeShard(shard)
            current = shard
        if params:
            import mlx.core as mx

            matrix = mx.dequantize(
                read_mlx(name + ".weight", shard),
                read_mlx(name + ".scales", params["scales"]),
                read_mlx(name + ".biases", params["biases"]),
                group_size=params["group_size"],
                bits=params["bits"],
            )
            dense = torch.from_numpy(np.array(matrix.astype(mx.float32)))
            del matrix
        else:
            with safe_open(shard, framework="pt", device="cpu") as weights:
                dense = weights.get_tensor(name + ".weight").float()
                if name.startswith("transformer.h."):
                    dense = dense.T.contiguous()
        if dense.shape != (rows, columns):
            raise ValueError(f"Invalid matrix shape for {name}.")
        for i, term in enumerate(decompose(dense)):
            for field, tensor in zip(FIELDS, term):
                a = tensor.numpy()
                tensors[f"{name}.{i}.{field}"] = (
                    _pack_latent(a) if field in ("u", "v") else np.ascontiguousarray(a)
                )
        del dense
        progress("Packing binary projections", index, len(matrices))
    if not tensors:
        raise ValueError("No compatible MLX projections found.")
    progress("Writing LittleBit factors", len(matrices), len(matrices))
    save_file(tensors, out, metadata={"format": "lmengine-overlay-v1", "source": out.stem})


def validate(path, stamp):
    if not path.is_file() or path.is_symlink() or path.resolve() != path:
        raise ValueError("Expected a local projection overlay.")
    stat = path.stat()
    return _validate(path, stamp, stat.st_ino, stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=64)
def _validate(path, stamp, inode, size, mtime_ns):
    try:
        with safe_open(path, framework="numpy") as data:
            names = {key.rsplit(".", 2)[0] for key in data.keys()}
            if (
                data.metadata() != {"format": "lmengine-overlay-v1", "source": stamp}
                or not names
                or any(not PROJECTION.fullmatch(name + ".weight") for name in names)
                or set(data.keys())
                != {f"{name}.{i}.{field}" for name in names for i in range(2) for field in FIELDS}
            ):
                raise ValueError("Invalid LittleBit factors.")
            for name in names:
                for i in range(2):
                    fields = {key: data.get_slice(f"{name}.{i}.{key}") for key in FIELDS}
                    rows, rank, input_rank, cols = (fields[k].get_shape()[0] for k in FIELDS[2:])
                    if not min(rows, rank, cols) or rank != input_rank:
                        raise ValueError("Invalid rank or matrix dimensions.")
                    shapes = (
                        [rows, (rank + 31) // 32],
                        [rank, (cols + 31) // 32],
                        [rows],
                        [rank],
                        [rank],
                        [cols],
                    )
                    for key, shape in zip(FIELDS, shapes):
                        dtype = "U32" if key in ("u", "v") else "F32"
                        if fields[key].get_shape() != shape or fields[key].get_dtype() != dtype:
                            raise ValueError("Invalid factor shape or type.")
            return frozenset(names)
    except Exception as exc:
        raise ValueError("Invalid or incomplete LittleBit overlay.") from exc


def install(model, path):
    """Replace the original linear operators before materializing their weights."""
    import mlx.nn as nn
    from mlx.utils import tree_unflatten

    from .checkpoint import Factor
    from .mlx_backend import PackedLinear

    names = validate(path, path.stem)
    modules = dict(model.named_modules())
    updates = []
    with safe_open(path, framework="numpy") as data:
        for name in sorted(names):
            target = name if name in modules else name.removeprefix("language_model.")
            layer = modules.get(target)
            if not isinstance(layer, (nn.Linear, nn.QuantizedLinear)):
                raise ValueError(f"No matching MLX linear projection for {target}.")
            rows, cols = layer.weight.shape
            dtype = layer.weight.dtype
            if isinstance(layer, nn.QuantizedLinear):
                cols = cols * 32 // layer.bits
                dtype = layer.scales.dtype
            factors = [
                Factor(*(data.get_tensor(f"{name}.{i}.{field}") for field in FIELDS)) for i in range(2)
            ]
            packed = PackedLinear(factors, (rows, cols), dtype)
            if "bias" in layer:
                packed.bias = layer.bias
            updates.append((target, packed))
    model.update_modules(tree_unflatten(updates))
    installed = dict(model.named_modules())
    if any(installed.get(key) is not layer for key, layer in updates):
        raise ValueError("Failed to install MLX projections.")


def install_torch(model, path):
    """Keep one-bit signs resident and expand only the current factors for GEMM."""
    import torch
    from torch import nn
    from transformers.pytorch_utils import Conv1D

    class Term(nn.Module):
        def __init__(self, tensors, prefix, weight):
            super().__init__()
            for key in FIELDS:
                value = tensors.get_tensor(prefix + key)
                if key in ("u", "v"):
                    array = torch.from_numpy(value.view(np.uint8)).to(weight.device)
                else:
                    array = torch.from_numpy(value).to(weight)
                self.register_buffer(key, array)

        def signs(self, words, width):
            shifts = torch.arange(8, device=words.device, dtype=torch.uint8)
            bits = ((words.unsqueeze(-1) >> shifts) & 1).flatten(1)[:, :width]
            return 1 - 2 * bits.to(self.u1.dtype)

        def forward(self, x):
            hidden = nn.functional.linear(x * self.v2, self.signs(self.v, self.v2.numel()))
            return (
                nn.functional.linear(hidden * self.v1 * self.u2, self.signs(self.u, self.u2.numel()))
                * self.u1
            )

    class Projection(nn.Module):
        def __init__(self, tensors, name, layer):
            super().__init__()
            self.bias = layer.bias
            self.terms = nn.ModuleList([Term(tensors, f"{name}.{i}.", layer.weight) for i in range(2)])
            shape = layer.weight.T.shape if isinstance(layer, Conv1D) else layer.weight.shape
            if any((t.u1.numel(), t.v2.numel()) != shape for t in self.terms):
                raise ValueError(f"Projection size mismatch for {name}.")

        def forward(self, x):
            result = self.terms[0](x) + self.terms[1](x)
            return result if self.bias is None else result + self.bias

    names = validate(path, path.stem)
    with safe_open(path, framework="numpy") as tensors:
        for name in sorted(names):
            layer = model.get_submodule(name)
            if not isinstance(layer, (nn.Linear, Conv1D)):
                raise ValueError(f"Unsupported projection {name}.")
            model.set_submodule(name, Projection(tensors, name, layer).eval(), strict=True)
