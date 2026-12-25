"""Packed MLX and Transformers projection overlays. Keep unselected weights shared.

Read each matrix independently from safetensors. MLX affine groups may have
different bit widths even in the same checkpoint. Never unpack a whole model.
"""

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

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
ROUTED = re.compile(
    r"(?:language_model\.)?model\.layers\.\d+\.mlp\.switch_mlp\.(?:gate|up|down)_proj\.weight"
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


@dataclass(frozen=True)
class Matrix:
    shard: Path
    name: str
    rows: int
    columns: int
    params: dict | None
    experts: int | None
    source_bytes: int
    scale_bytes: int


def _matrices(source, percent):
    config = json.loads((source / "config.json").read_text())
    quant = config.get("quantization") or {}
    if not isinstance(quant, dict):
        raise ValueError("Expected an MLX quantization configuration.")
    # Qwen4 attention and delta-state projections are quality sensitive.
    # Shared experts are always included. Routed banks are opt-in.
    qwen = config.get("model_type") in modes.QWEN4
    files, sizes, dtypes = {}, {}, {}
    for shard in sorted(source.glob("*.safetensors")):
        if shard.is_symlink():
            raise ValueError("Expected local weight shards.")
        with safe_open(shard, framework="numpy") as reader:
            for key in reader.keys():
                if key in files:
                    raise ValueError("Duplicate tensors across safetensors shards.")
                files[key] = shard
                tensor = reader.get_slice(key)
                dtypes[key] = tensor.get_dtype()
                sizes[key] = tensor.get_shape()

    pattern = ROUTED if qwen else PROJECTION
    eligible = [key for key in files if pattern.fullmatch(key)]
    if percent:
        if not eligible:
            raise ValueError(
                "No compatible routed expert banks found." if qwen else "No compatible projections found."
            )
        # Prefer the middle layers, then expand outwards in a stable order.
        layers = {k: int(re.search(r"\.(?:layers|h)\.(\d+)\.", k)[1]) for k in eligible}
        center = min(layers.values()) + max(layers.values())
        eligible.sort(key=lambda k: (abs(2 * layers[k] - center), layers[k], k))
        selected = set(eligible[: max(1, len(eligible) * percent // 100)])
    else:
        selected = set() if qwen else set(eligible)
    count = len(selected)
    if qwen:
        selected.update(k for k in files if ".shared_expert." in k and PROJECTION.fullmatch(k))

    matrices = []
    for key in sorted(selected, key=lambda k: (files[k], k)):
        name = key.removesuffix(".weight")
        routed = bool(ROUTED.fullmatch(key))
        shape = sizes[key]
        if len(shape) != (3 if routed else 2) or min(shape) <= 0:
            raise ValueError(f"Invalid matrix shape for {name}.")
        experts = shape[0] if routed else None
        rows, columns = shape[-2:]
        if name.startswith("transformer.h."):
            rows, columns = columns, rows
        params = None
        scale_bytes = 4 if dtypes[key] == "F32" else 2
        original = rows * columns * scale_bytes
        if dtypes[key] == "U32":
            params = quant.get(name, quant)
            scales, biases = name + ".scales", name + ".biases"
            if (
                not isinstance(params, dict)
                or params.get("mode", "affine") != "affine"
                or params.get("bits") not in (2, 3, 4, 5, 6, 8)
                or params.get("group_size") not in (32, 64, 128)
                or not {scales, biases} <= files.keys()
            ):
                raise ValueError(f"Expected affine MLX weights and scales together for {name}.")
            width, remainder = divmod(columns * 32, params["bits"])
            groups, padding = divmod(width, params["group_size"])
            if (
                remainder
                or padding
                or sizes[scales] != [*shape[:-1], groups]
                or sizes[biases] != sizes[scales]
                or dtypes[scales] != dtypes[biases]
                or dtypes[scales] not in ("F32", "F16", "BF16")
            ):
                raise ValueError(f"Invalid affine MLX group dimensions or dtype for {name}.")
            scale_bytes = 4 if dtypes[scales] == "F32" else 2
            original = rows * columns * 4 + 2 * scale_bytes * rows * groups
            columns = width
            params = {**params, "scales": files[scales], "biases": files[biases]}
        elif dtypes[key] not in ("BF16", "F16", "F32"):
            raise ValueError(f"Unsupported MLX weight type for {name}.")
        matrices.append(Matrix(files[key], name, rows, columns, params, experts, original, scale_bytes))
    if not matrices:
        raise ValueError("No compatible attention or MLP projections found.")
    return matrices, count, len(eligible)


def projection_plan(source, percent=None, mlx=True):
    size = peak = savings = 0
    try:
        matrices, count, total = _matrices(source, percent)
    except SafetensorError as exc:
        raise ValueError("Cannot read the safetensors header. Check for incomplete weight shards.") from exc
    for matrix in matrices:
        rows, columns, copies = matrix.rows, matrix.columns, matrix.experts or 1
        rank = factor_rank(rows, columns)
        signs = 4 * (rows * ((rank + 31) // 32) + rank * ((columns + 31) // 32))
        size += 2 * (copies * (signs + 4 * (rows + columns + 2 * rank)) + 1024)
        scales = matrix.scale_bytes * (rows + columns + (rank if mlx else 2 * rank))
        savings += copies * (matrix.source_bytes - 2 * (signs + scales))
        peak = max(peak, rows * columns * 24)
    return dict(
        estimated_bytes=size,
        peak=peak + 2 * size,
        estimated_savings_bytes=savings,
        selected_count=count,
        eligible_count=total,
    )


def estimate(source, percent=None):
    plan = projection_plan(source, percent)
    return plan["estimated_bytes"], plan["peak"]


def convert(source, out, progress, percent=None):
    import torch

    from .checkpoint import _pack_latent, _SafeShard
    from .packing import decompose

    matrices, _, _ = _matrices(source, percent)
    tensors = {}
    total = sum(m.experts or 1 for m in matrices)
    done = 0

    @lru_cache(maxsize=3)
    def shard(path):
        return _SafeShard(path)

    def read_mlx(key, path, index):
        import mlx.core as mx

        data = shard(path)
        values = data.array(key)
        array = mx.array(values if index is None else values[index])
        return array.view(mx.bfloat16) if data.dtype(key) == "BF16" else array

    def read_matrix(m, index):
        if m.params:
            import mlx.core as mx

            matrix = mx.dequantize(
                read_mlx(m.name + ".weight", m.shard, index),
                read_mlx(m.name + ".scales", m.params["scales"], index),
                read_mlx(m.name + ".biases", m.params["biases"], index),
                group_size=m.params["group_size"],
                bits=m.params["bits"],
            )
            return torch.from_numpy(np.array(matrix.astype(mx.float32)))
        with safe_open(m.shard, framework="pt", device="cpu") as weights:
            tensor = weights.get_slice(m.name + ".weight")
            dense = (tensor[:] if index is None else tensor[index]).float()
            return dense.T.contiguous() if m.name.startswith("transformer.h.") else dense

    for m in matrices:
        # Dequantize one expert at a time. Store the bank contiguously so
        # inference can address just the experts selected for each token.
        for expert in range(m.experts or 1):
            dense = read_matrix(m, expert if m.experts else None)
            if dense.shape != (m.rows, m.columns):
                raise ValueError(f"Invalid matrix shape for {m.name}.")
            for i, term in enumerate(decompose(dense)):
                for field, tensor in zip(FIELDS, term):
                    key = f"{m.name}.{i}.{field}"
                    a = tensor.numpy()
                    packed = _pack_latent(a) if field in ("u", "v") else np.ascontiguousarray(a)
                    if m.experts:
                        if not expert:
                            tensors[key] = np.empty((m.experts, *packed.shape), dtype=packed.dtype)
                        tensors[key][expert] = packed
                    else:
                        tensors[key] = packed
            del dense
            done += 1
            if not m.experts or done % 8 == 0 or done == total:
                progress("Packing binary projections", done, total)
    progress("Writing LittleBit factors", total, total)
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
                or any(
                    not (PROJECTION.fullmatch(name + ".weight") or ROUTED.fullmatch(name + ".weight"))
                    for name in names
                )
                or set(data.keys())
                != {f"{name}.{i}.{field}" for name in names for i in range(2) for field in FIELDS}
            ):
                raise ValueError("Invalid LittleBit factors.")
            for name in names:
                routed = ROUTED.fullmatch(name + ".weight")
                prefix = data.get_slice(f"{name}.0.u1").get_shape()[:1] if routed else []
                if routed and (not prefix or not prefix[0]):
                    raise ValueError("Invalid expert dimension.")
                for i in range(2):
                    fields = {key: data.get_slice(f"{name}.{i}.{key}") for key in FIELDS}
                    rows, rank, input_rank, cols = (fields[k].get_shape()[-1] for k in FIELDS[2:])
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
                        if fields[key].get_shape() != prefix + shape or fields[key].get_dtype() != dtype:
                            raise ValueError("Invalid factor shape or type.")
            return frozenset(names)
    except Exception as exc:
        raise ValueError("Invalid or incomplete LittleBit overlay.") from exc


def install(model, path):
    """Replace the original linear operators before materializing their weights."""
    import mlx.nn as nn
    from mlx.utils import tree_unflatten

    from .checkpoint import Factor
    from .mlx_backend import PackedLinear, PackedSwitchLinear

    names = validate(path, path.stem)
    modules = dict(model.named_modules())
    updates = []
    with safe_open(path, framework="numpy") as data:
        for name in sorted(names):
            target = name if name in modules else name.removeprefix("language_model.")
            layer = modules.get(target)
            routed = ROUTED.fullmatch(name + ".weight")
            if routed:
                if not hasattr(layer, "weight") or layer.weight.ndim != 3:
                    raise ValueError(f"No matching MLX expert bank for {target}.")
            elif not isinstance(layer, (nn.Linear, nn.QuantizedLinear)):
                raise ValueError(f"No matching MLX linear projection for {target}.")
            *prefix, rows, cols = layer.weight.shape
            dtype = layer.weight.dtype
            if isinstance(layer, nn.QuantizedLinear) or (routed and hasattr(layer, "bits")):
                cols = cols * 32 // layer.bits
                dtype = layer.scales.dtype
            factors = [
                Factor(*(data.get_tensor(f"{name}.{i}.{field}") for field in FIELDS)) for i in range(2)
            ]
            cls = PackedSwitchLinear if routed else PackedLinear
            packed = cls(factors, (*prefix, rows, cols), dtype)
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
