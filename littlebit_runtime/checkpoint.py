"""Lazy access to SamsungLabs/LittleBit inference and training checkpoints."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors import safe_open


_STORAGE_DTYPES = {
    "BF16": "<u2", "F16": "<f2", "F32": "<f4", "F64": "<f8",
    "I8": "i1", "I16": "<i2", "I32": "<i4", "I64": "<i8",
    "U8": "u1", "U16": "<u2", "U32": "<u4", "U64": "<u8",
    "BOOL": "?",
}
_FACTOR_NAMES = {"U", "V", "u1", "u2", "v1", "v2"}
_MATRIX_NAMES = {"U", "V", "U_R", "V_R"}
_COMPONENTS = _FACTOR_NAMES | {name + "_R" for name in _FACTOR_NAMES}
_COMPONENTS |= {name + suffix for name in _MATRIX_NAMES for suffix in ("_packed", "_shape")}
_STATS = {"_eff_bit_target", "_split_dim_final", "_eff_bit_actual"}


def _read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


class _SafeShard:
    def __init__(self, path):
        # Validate the entire index and its bounds with the upstream format reader.
        # Use its validated offsets for memory-mapped BF16 access even on NumPy
        # installations without a native bfloat16 dtype.
        with safe_open(path, framework="np"):
            pass
        with path.open("rb") as file:
            length, = struct.unpack("<Q", file.read(8))
            self.header = json.loads(file.read(length))
        self.header.pop("__metadata__", None)
        self.offset = 8 + length
        self.data = np.memmap(path, dtype=np.uint8, mode="r")

    def keys(self):
        return self.header.keys()

    def dtype(self, key):
        return self.header[key]["dtype"]

    def array(self, key):
        item = self.header[key]
        try:
            dtype = _STORAGE_DTYPES[item["dtype"]]
        except KeyError:
            raise ValueError(f"{key} has unsupported tensor dtype {item['dtype']}") from None
        return np.ndarray(
            item["shape"], dtype=dtype, buffer=self.data,
            offset=self.offset + item["data_offsets"][0],
        )


class _TorchShard:
    def __init__(self, path):
        try:
            import torch
        except ImportError:
            raise ImportError("Reading .bin or .pt checkpoints requires PyTorch") from None
        try:
            self.data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except RuntimeError as error:
            # Pre-zip PyTorch state dicts cannot be memory-mapped.
            if "mmap can only be used" not in str(error):
                raise
            self.data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(self.data, dict) or not all(
            isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in self.data.items()
        ):
            raise ValueError(f"Expected a flat PyTorch state dict in {path}")
        self.torch = torch

    def keys(self):
        return self.data.keys()

    def dtype(self, key):
        tensor = self.data[key]
        if tensor.dtype == self.torch.bfloat16:
            return "BF16"
        dtype = tensor.detach().numpy().dtype
        return next(name for name, code in _STORAGE_DTYPES.items()
                    if name != "BF16" and np.dtype(code) == dtype)

    def array(self, key):
        tensor = self.data[key].detach()
        if tensor.dtype == self.torch.bfloat16:
            return tensor.view(self.torch.uint16).numpy()
        return tensor.numpy()


def _unpack(words, columns):
    """Decode little-endian words without including unused row padding."""
    byte_rows = np.ascontiguousarray(words, dtype="<u4").view(np.uint8)
    bits = np.unpackbits(byte_rows, axis=1, count=columns, bitorder="little")
    return 1 - 2 * bits.view(np.int8)


def _pack_latent(latent):
    # STEBinary and SmoothSign both map every negative element to -1 and zero to +1.
    bits = np.packbits(latent < 0, axis=1, bitorder="little")
    pad_bytes = -bits.shape[1] % 4
    if pad_bytes:
        bits = np.pad(bits, ((0, 0), (0, pad_bytes)))
    return np.ascontiguousarray(bits).view("<u4")


@dataclass(frozen=True)
class Factor:
    """Packed U[out,rank], V[rank,in] and four scale vectors, in checkpoint order."""

    u: np.ndarray
    v: np.ndarray
    u1: np.ndarray
    u2: np.ndarray
    v1: np.ndarray
    v2: np.ndarray


class Checkpoint:
    """Open a local HF-format LittleBit directory without loading model code."""

    def __init__(self, path):
        self.path = Path(path).expanduser()
        self.config = _read_json(self.path / "config.json")
        quant_config = self.path / "littlebit_config.json"
        self.littlebit_config = _read_json(quant_config) if quant_config.is_file() else {}
        self._safe_shards = {}
        self._last_bin_path = None
        self._last_bin = None
        self._locations = self._weight_map()

        modules = {}
        ordinary = []
        for name in self._locations:
            prefix, dot, field = name.rpartition(".")
            if dot and field in _COMPONENTS:
                modules.setdefault(prefix, set()).add(field)
            else:
                ordinary.append(name)
        if not modules:
            raise ValueError(f"No LittleBit factors in {self.path}")
        for prefix, fields in modules.items():
            if prefix + ".weight" in self._locations:
                raise ValueError(f"{prefix} has both a dense weight and LittleBit factors")
            self._validate_fields(prefix, fields)
        self._modules = modules
        self.projections = tuple(sorted(modules))
        self.tensor_names = tuple(sorted(
            name for name in ordinary if not (
                name.rpartition(".")[0] in modules and name.rpartition(".")[2] in _STATS
            )
        ))

    def _shard(self, path):
        if path.suffix == ".safetensors":
            if path not in self._safe_shards:
                self._safe_shards[path] = _SafeShard(path)
            return self._safe_shards[path]
        if path.suffix not in {".bin", ".pt"}:
            raise ValueError(f"Unsupported weights file {path}")
        if path != self._last_bin_path:
            self._last_bin = _TorchShard(path)
            self._last_bin_path = path
        return self._last_bin

    def _weight_map(self):
        for base in ("model.safetensors", "pytorch_model.bin", "model_state.pt"):
            index = self.path / (base + ".index.json")
            single = self.path / base
            if index.is_file():
                weights = _read_json(index)["weight_map"]
                if not isinstance(weights, dict) or not weights:
                    raise ValueError(f"Invalid weight map in {index}")
                # Upstream's .pt fallback writes a single-file safetensors index
                # even when only model_state.pt was saved.
                if (base == "model.safetensors" and set(weights.values()) == {base}
                        and not single.exists() and (self.path / "model_state.pt").is_file()):
                    continue
                locations = {}
                for name, filename in weights.items():
                    relative = Path(filename)
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError(f"Invalid checkpoint shard path {filename}")
                    locations[name] = self.path / relative
                for path in set(locations.values()):
                    if not path.is_file():
                        raise FileNotFoundError(f"Checkpoint index refers to missing shard {path}")
                return locations
            if single.is_file():
                return dict.fromkeys(self._shard(single).keys(), single)
        raise FileNotFoundError(f"No model.safetensors, PyTorch weights or HF shard index in {self.path}")

    @staticmethod
    def _validate_fields(prefix, fields):
        residual = any(field.partition("_")[2].split("_")[0] == "R" for field in fields)
        expected = set()
        for suffix in (("", "_R") if residual else ("",)):
            for name in ("U", "V"):
                key = name + suffix
                if key in fields:
                    expected.add(key)
                else:
                    expected.update((key + "_shape", key + "_packed"))
            expected.update(name + suffix for name in ("u1", "u2", "v1", "v2"))
        if fields != expected:
            missing, extra = sorted(expected - fields), sorted(fields - expected)
            raise ValueError(f"Incomplete or ambiguous factors at {prefix}. Missing {missing}, extra {extra}")

    def dtype(self, name):
        """Return the safetensors dtype tag, including BF16 for a bfloat16 tensor."""
        return self._shard(self._locations[name]).dtype(name)

    def tensor(self, name, *, bf16_bits=False):
        """Return a CPU array. BF16 is promoted to float32 unless raw bits are requested."""
        shard = self._shard(self._locations[name])
        array = shard.array(name)
        if not bf16_bits and shard.dtype(name) == "BF16":
            wide = array.astype(np.uint32)
            np.left_shift(wide, 16, out=wide)
            return wide.view(np.float32)
        return array

    def _matrix(self, name, shape):
        if name in self._locations:
            latent = self.tensor(name)
            if latent.shape != shape or latent.dtype.kind not in "if":
                raise ValueError(f"{name}: expected a numeric latent of shape {shape}, got {latent.shape}/{latent.dtype}")
            return _pack_latent(latent)
        shape_array = self.tensor(name + "_shape")
        if (shape_array.shape != (2,) or shape_array.dtype.kind not in "iu"
                or tuple(shape_array) != shape):
            raise ValueError(f"{name}: saved shape {shape_array.tolist()} disagrees with scales {shape}")
        packed = self.tensor(name + "_packed")
        expected = (shape[0], (shape[1] + 31) // 32)
        if packed.dtype not in (np.int32, np.uint32) or packed.shape != expected:
            raise ValueError(f"{name}: expected 32-bit packed words of shape {expected}, got {packed.shape}/{packed.dtype}")
        return packed.view(np.uint32)

    def _scale(self, name):
        data = self.tensor(name)
        if (data.ndim not in (1, 2) or (data.ndim == 2 and data.shape[0] != 1)
                or data.size == 0 or data.dtype.kind != "f"):
            raise ValueError(f"{name}: expected a non-empty floating scale vector, got {data.shape}/{data.dtype}")
        return data.reshape(-1)

    def factors(self, prefix):
        """Load one projection's primary and optional residual terms in forward order."""
        fields = self._modules[prefix]
        factors = []
        for suffix in (("", "_R") if "u1_R" in fields else ("",)):
            u1, u2, v1, v2 = [self._scale(f"{prefix}.{name}{suffix}") for name in ("u1", "u2", "v1", "v2")]
            if u2.size != v1.size:
                raise ValueError(f"{prefix}: conflicting latent rank in u2{suffix} and v1{suffix}")
            if factors and (u1.size != factors[0].u1.size or v2.size != factors[0].v2.size):
                raise ValueError(f"{prefix}: residual input/output dimensions differ from main term")
            u = self._matrix(f"{prefix}.U{suffix}", (u1.size, u2.size))
            v = self._matrix(f"{prefix}.V{suffix}", (v1.size, v2.size))
            factors.append(Factor(u, v, u1, u2, v1, v2))
        return tuple(factors)

    def dense_weight(self, prefix, dtype=np.float32):
        """Reconstruct [out,in] in FP32 row blocks, then cast to the requested format."""
        factors = self.factors(prefix)
        rows, columns = factors[0].u1.size, factors[0].v2.size
        result = np.empty((rows, columns), dtype=dtype)
        scaled_v = []
        for part in factors:
            v = _unpack(part.v, columns).astype(np.float32)
            v *= (part.u2.astype(np.float32) * part.v1.astype(np.float32))[:, None]
            scaled_v.append(v)
        block = max(1, (16 * 1024 * 1024) // (columns * 4))
        for start in range(0, rows, block):
            span = slice(start, start + block)
            total = None
            for part, v in zip(factors, scaled_v):
                u = _unpack(part.u[span], part.u2.size).astype(np.float32)
                term = u @ v
                term *= part.u1[span, None]
                term *= part.v2
                if total is None:
                    total = term
                else:
                    total += term
            result[span] = total
        return result
