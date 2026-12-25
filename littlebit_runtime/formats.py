"""Offline checkpoint conversion. Inspect headers in the UI process, read weights in the worker."""

from __future__ import annotations

import importlib.util
import json
import math
import platform
import re
import shutil
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

from .packing import ROOT, _close, _progress

# These dense decoders share HF and MLX parameter names and matrix layouts.
SHARED = {"llama", "mistral", "qwen2", "qwen3"}
GGUF_ARCHES = SHARED | {"gpt2"}
FLOATS = {"f16": "float16", "bf16": "bfloat16", "f32": "float32"}
GGUF_TYPES = {"4bit": "Q4_0", "8bit": "Q8_0", "f16": "F16", "bf16": "BF16", "f32": "F32"}
SHARD_SIZE = 512 * 2**20
AUXILIARY = {
    "generation_config.json", "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
    "sentencepiece.bpe.model", "special_tokens_map.json", "preprocessor_config.json",
    "processor_config.json", "chat_template.jinja", "added_tokens.json", "merges.txt",
    "vocab.json", "vocab.txt",
}


def _checkpoint(path):
    """Return the physical shards, logical dense shapes and per-module affine settings."""
    from safetensors import SafetensorError, safe_open

    config = json.loads((path / "config.json").read_text())
    quant = config.get("quantization") or {}
    if not isinstance(quant, dict) or (config.get("quantization_config") and not quant):
        raise ValueError("Only dense and MLX affine safetensors are supported.")
    index = path / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"] if index.is_file() else None
    if mapping:
        files = [path / name for name in sorted(set(mapping.values()))]
    elif (path / "model.safetensors").is_file():
        files = [path / "model.safetensors"]
    else:
        files = sorted(path.glob("model-*.safetensors"))
    shards, headers = {}, {}
    for file in files:
        if file.parent != path or file.resolve() != file or file.suffix != ".safetensors" or file.name.startswith("."):
            raise ValueError("Use local safetensors shards inside the checkpoint folder.")
        try:
            with safe_open(file, framework="numpy") as reader:
                for key in reader.keys():
                    if key in shards or (mapping and mapping.get(key) != file.name):
                        raise ValueError(f"Duplicate or incorrectly indexed tensor {key}.")
                    tensor = reader.get_slice(key)
                    headers[key] = (tensor.get_dtype(), tensor.get_shape())
                    shards[key] = file
        except SafetensorError as exc:
            raise ValueError(f"Invalid safetensors header in {file.name}.") from exc
    if not headers or (mapping and mapping.keys() != headers.keys()):
        raise ValueError("Choose a complete safetensors checkpoint or a single GGUF.")
    shapes, packed = {}, {}
    for key, (dtype, shape) in headers.items():
        if dtype == "U32" and key.endswith(".weight"):
            prefix = key[:-7]
            params = quant.get(prefix, quant)
            if not isinstance(params, dict) or params.get("mode", "affine") != "affine":
                raise ValueError(f"Unsupported MLX quantization for {key}.")
            bits, group = params.get("bits"), params.get("group_size")
            if (type(bits) is not int or bits not in (2, 4, 8) or type(group) is not int
                    or group not in (32, 64, 128) or len(shape) < 2):
                raise ValueError(f"Unsupported MLX packing for {key}.")
            shape = [*shape[:-1], shape[-1] * (32 // bits)]
            for suffix in (".scales", ".biases"):
                meta = headers.get(prefix + suffix)
                if (not meta or meta[0] not in ("F16", "F32", "BF16")
                        or meta[1] != [*shape[:-1], shape[-1] // group] or shape[-1] % group):
                    raise ValueError(f"Invalid affine scale or bias shape for {key}.")
            packed[key] = (bits, group)
        elif key.endswith((".scales", ".biases")):
            continue
        elif dtype not in ("F16", "F32", "BF16", "I64", "I32", "BOOL"):
            raise ValueError(f"Unsupported source tensor type {dtype} in {key}.")
        shapes[key] = shape
    if len(shapes) + 2 * len(packed) != len(headers) or bool(quant) != bool(packed):
        raise ValueError("The checkpoint does not contain a complete set of MLX affine weights.")
    return config, shards, shapes, packed


def _reader(path):
    import gguf

    if re.search(r"-\d{5}-of-\d{5}\.gguf$", path.name):
        raise ValueError("Merge split GGUF files before converting.")
    try:
        reader = gguf.GGUFReader(path)
    except (IndexError, KeyError, OverflowError) as exc:
        raise ValueError("Invalid GGUF header or unsupported tensor type.") from exc
    if (not reader.tensors or reader.endianess != gguf.GGUFEndian.LITTLE
            or reader.get_field("split.count") or any(".lb_" in t.name for t in reader.tensors)):
        raise ValueError("Choose a single ordinary little-endian GGUF with weights.")
    return reader


def _group(key, shape, packed, original):
    if packed:
        return packed[key][1] if key in packed else None
    if original:
        return original.get(key)
    if key.endswith(".weight") and len(shape) == 2 and shape[-1] % 32 == 0:
        return 64 if shape[-1] % 64 == 0 else 32
    return None


def _affine_groups(config):
    groups = config.get("lmengine_affine_groups", {})
    if not isinstance(groups, dict) or any(type(g) is not int or g not in (32, 64, 128) for g in groups.values()):
        raise ValueError("Invalid MLX group map.")
    return groups


def options(model, root):
    if model.source_id or model.retrained or model.littlebit or model.overlay or model.backend.startswith("coconut"):
        raise ValueError("Choose the original checkpoint. Converting this variant would drop its custom features.")
    if not model.available:
        raise ValueError(model.reason or "This checkpoint is unavailable.")
    arch = model.architecture
    gguf = model.path.is_file()
    mlx = model.backend == "mlx"
    packed, original = {}, {}
    if gguf:
        reader = _reader(model.path)
        shapes = {t.name: list(map(int, reversed(t.shape))) for t in reader.tensors}
        quantized = any(t.tensor_type.name not in ("F16", "BF16", "F32") for t in reader.tensors)
        source = "GGUF · " + max(reader.tensors, key=lambda t: t.n_elements).tensor_type.name
        overhead = model.path.stat().st_size - sum(t.n_bytes for t in reader.tensors)
    else:
        config, _, shapes, packed = _checkpoint(model.path)
        original = _affine_groups(config)
        quantized = bool(packed)
        source = "MLX" if mlx else "Safetensors"
        if packed:
            source += " · " + " / ".join(f"{b}-bit" for b in sorted({p[0] for p in packed.values()}))
        elif config.get("dtype") in FLOATS.values():
            source += " · " + config["dtype"]
        overhead = sum(p.stat().st_size for p in model.path.iterdir() if p.name in AUXILIARY)
    native = mlx and arch not in SHARED
    choices = {}
    reasons = {}
    if not gguf and (arch not in GGUF_ARCHES or native):
        reasons["gguf"] = f"The local GGUF exporter has no compatible mapping for {arch}."
    if gguf and arch not in GGUF_ARCHES:
        reasons["safetensors"] = f"Cannot restore a Transformers checkpoint for {arch} from GGUF."
    if arch not in SHARED and not mlx:
        reasons["mlx"] = f"MLX export is unavailable for {arch}."
    if platform.system() != "Darwin" or platform.machine() != "arm64" or not importlib.util.find_spec("mlx_lm"):
        reasons["mlx"] = "MLX output requires the Apple Silicon MLX backend."
    for target in ("safetensors", "mlx", "gguf"):
        if target in reasons:
            continue
        types = list(FLOATS) if target == "safetensors" else list(GGUF_TYPES)
        if target == "mlx" and native and not (packed or original):
            types = list(FLOATS)
        choices[target] = {}
        for precision in types:
            size = overhead
            reduced = False
            for key, shape in shapes.items():
                count = math.prod(shape)
                group = _group(key, shape, packed, original)
                if precision in FLOATS:
                    size += count * (4 if precision == "f32" or (target == "gguf" and len(shape) < 2) else 2)
                elif target == "mlx" and group:
                    size += count * int(precision[0]) // 8 + count // group * 4
                    reduced = True
                elif target == "gguf" and len(shape) >= 2 and shape[-1] % 32 == 0 and key.endswith(".weight"):
                    size += count // 32 * (18 if precision == "4bit" else 34)
                    reduced = True
                else:
                    size += count * 4
            if not reduced and precision not in FLOATS:
                continue
            # llama.cpp spools tensors to a temporary file before writing the header and payload.
            required = int(size * 1.03) * (2 if target == "gguf" and not gguf else 1) + 32 * 2**20
            choices[target][precision] = dict(bytes=int(size), required=int(required))
        if not choices[target]:
            del choices[target]
            reasons[target] = "No compatible matrices for this precision."
    if not choices:
        raise ValueError(" ".join(reasons.values()))
    return dict(source=source, quantized=quantized, native=native, choices=choices, reasons=reasons,
                free=shutil.disk_usage(root).free)


def _dense(key, read, packed):
    """Unpack unsigned MLX affine codes, low bits first. Bound scratch space for MoE tensors."""
    import torch

    data = read(key)
    if key not in packed:
        return data
    bits, group = packed[key]
    scales, biases = read(key[:-7] + ".scales"), read(key[:-7] + ".biases")
    width = 32 // bits
    shifts = torch.arange(width, dtype=torch.int32) * bits
    result = torch.empty((*data.shape[:-1], data.shape[-1] * width), dtype=torch.float32)
    dst = result.view(-1, group)
    words = data.view(torch.int32).view(-1, group // width)
    for start in range(0, len(dst), 65536):
        section = slice(start, start + 65536)
        codes = (words[section, :, None] >> shifts) & ((1 << bits) - 1)
        dst[section].copy_(codes.view(-1, group))
        dst[section].mul_(scales.view(-1, 1)[section]).add_(biases.view(-1, 1)[section])
    return result


def _quantize(weight, bits, group):
    import mlx.core as mx
    import numpy as np
    import torch

    # MLX's affine implementation handles constant rows and packs uint32 words.
    data = mx.array(weight.float().numpy())
    values, scales, biases = mx.quantize(data, group_size=group, bits=bits, mode="affine", stream=mx.cpu)
    return (torch.from_numpy(np.array(values)), torch.from_numpy(np.array(scales)).bfloat16(),
            torch.from_numpy(np.array(biases)).bfloat16())


def _save_shards(folder, items, mlx):
    from safetensors.torch import save_file

    files, batch, mapping = [], {}, {}
    total = size = 0

    def flush():
        name = folder / f"part-{len(files)}"
        save_file(batch, name, metadata={"format": "mlx" if mlx else "pt"})
        files.append(name)
        batch.clear()

    for key, value in items:
        if key in mapping:
            raise ValueError(f"Duplicate output weight {key}.")
        if batch and size + value.nbytes > SHARD_SIZE:
            flush()
            size = 0
        batch[key] = value.contiguous()
        mapping[key] = len(files)
        total += value.nbytes
        size += value.nbytes
    if not batch:
        raise ValueError("No tensors to convert.")
    flush()
    names = ["model.safetensors"] if len(files) == 1 else [
        f"model-{i+1:05}-of-{len(files):05}.safetensors" for i in range(len(files))]
    for path, name in zip(files, names):
        path.rename(folder / name)
    if len(names) > 1:
        index = dict(metadata={"total_size": total}, weight_map={key: names[i] for key, i in mapping.items()})
        (folder / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))


def _save_checkpoint(folder, config, items, packed, target, precision, native):
    import torch

    mlx = target == "mlx" or native
    original = _affine_groups(config)
    for field in ("quantization", "quantization_config", "lmengine_format", "lmengine_affine_groups"):
        config.pop(field, None)
    dtype = FLOATS.get(precision, "bfloat16")
    for section in (config, config.get("text_config", {})):
        section["dtype"] = dtype
        if "torch_dtype" in section:
            section["torch_dtype"] = dtype
    if mlx:
        config["lmengine_format"] = "mlx"
    if native and precision in FLOATS:
        config["lmengine_affine_groups"] = {key: g for key, (_, g) in packed.items()} or original
    quant = {}

    def convert():
        for key, tensor in items:
            # Same-width MLX layers can pass through without a second rounding.
            passthrough = isinstance(tensor, tuple)
            group = packed[key][1] if passthrough else _group(key, tensor.shape, packed, original)
            if precision not in FLOATS and group:
                bits = int(precision[0])
                prefix = key[:-7]
                params = dict(bits=bits, group_size=group, mode="affine")
                if not quant:
                    quant.update(params)
                elif group != quant["group_size"]:
                    quant[prefix] = params
                values, scales, biases = tensor if passthrough else _quantize(tensor, bits, group)
                yield key, values
                yield prefix + ".scales", scales
                yield prefix + ".biases", biases
            elif tensor.is_floating_point():
                out = tensor.to(getattr(torch, dtype))
                if not torch.isfinite(out).all():
                    raise ValueError(f"Non-finite values in {key} at {dtype}. Try BF16 or FP32.")
                yield key, out
            else:
                yield key, tensor

    _save_shards(folder, convert(), mlx)
    if precision not in FLOATS and not quant:
        raise ValueError("No quantizable matrices in this checkpoint.")
    if quant:
        config["quantization"] = config["quantization_config"] = quant
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def _file_type(gguf, precision):
    return gguf.LlamaFileType["ALL_F32" if precision == "f32" else "MOSTLY_" + GGUF_TYPES[precision]]


def _rewrite_gguf(reader, file, precision):
    """Write the tensor directory first so re-encoding a GGUF needs only one output copy."""
    import gguf
    import numpy as np

    arch = reader.get_field("general.architecture").contents()
    writer = gguf.GGUFWriter(file, arch)
    types = gguf.GGMLQuantizationType
    try:
        for key, field in reader.fields.items():
            if key.startswith(("GGUF.", "split.", "quantize.")) or key in (
                    "general.architecture", "general.file_type", "general.quantization_version"):
                continue
            if key == "general.alignment":
                writer.add_custom_alignment(field.contents())
            else:
                writer.add_key_value(key, field.contents(), field.types[0],
                                     field.types[-1] if len(field.types) > 1 else None)
        writer.add_file_type(_file_type(gguf, precision))
        if precision not in FLOATS:
            writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
        targets = []
        for tensor in reader.tensors:
            shape = tuple(map(int, reversed(tensor.shape)))
            dtype = tensor.tensor_type
            if len(shape) >= 2 and tensor.name.endswith(".weight") and not tensor.name.endswith("_norm.weight"):
                dtype = types[GGUF_TYPES[precision]]
                if shape[-1] % gguf.GGML_QUANT_SIZES[dtype][0]:
                    dtype = types.F16
            block, size = gguf.GGML_QUANT_SIZES[dtype]
            writer.add_tensor_info(tensor.name, shape, np.float32, math.prod(shape) // block * size, raw_dtype=dtype)
            targets.append(dtype)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for i, (tensor, dtype) in enumerate(zip(reader.tensors, targets), 1):
            data = tensor.data
            if dtype != tensor.tensor_type:
                data = gguf.quantize(gguf.dequantize(data, tensor.tensor_type), dtype)
                if dtype == types.F16 and not np.isfinite(data).all():
                    raise ValueError(f"FP16 overflow in {tensor.name}. Try BF16 or FP32.")
            writer.write_tensor_data(data)
            _progress("Writing GGUF", i, len(targets))
    finally:
        _close(writer)


def _export_gguf(source, file, config, shapes, load, precision):
    from transformers import AutoTokenizer

    # Some upstream converters request remote custom tokenizer code. This is a
    # dedicated offline child process, and conversions must use installed classes.
    original = AutoTokenizer.from_pretrained

    def local_tokenizer(*args, **kwargs):
        kwargs.update(trust_remote_code=False, local_files_only=True)
        return original(*args, **kwargs)

    AutoTokenizer.from_pretrained = staticmethod(local_tokenizer)
    sys.path.insert(0, str(ROOT / "llama.cpp"))
    from conversion import ModelType, get_model_architecture, get_model_class
    from conversion.base import gguf

    for field in ("quantization", "quantization_config", "lmengine_format"):
        config.pop(field, None)
    if not config.get("architectures"):
        from transformers import AutoConfig, AutoModelForCausalLM
        cls = type(AutoConfig.for_model(**config))
        config["architectures"] = [AutoModelForCausalLM._model_mapping[cls].__name__]
    upstream = get_model_class(get_model_architecture(config, ModelType.TEXT))

    class Export(upstream):
        model_arch = upstream.model_arch

        def index_tensors(self, remote_hf_model_id=None):
            tensors = {}
            for name in shapes:
                item = self.filter_tensors((name, lambda n=name: load(n)))
                self._source_tensor_names[name] = item[0] if item else None
                if item:
                    tensors[item[0]] = item[1]
            return tensors

        def tensor_force_quant(self, name, new_name, bid, n_dims):
            kind = super().tensor_force_quant(name, new_name, bid, n_dims)
            if precision == "4bit" and isinstance(kind, bool):
                if n_dims < 2 or self._tensor_requires_f32(new_name, bid, n_dims):
                    return gguf.GGMLQuantizationType.F32
                return gguf.GGMLQuantizationType.Q4_0
            return kind

        def get_tensors(self):
            for i, item in enumerate(super().get_tensors(), 1):
                yield item
                _progress("Converting GGUF tensors", i, len(self.model_tensors))
            _progress("Writing GGUF", 0, 0)

    converter = Export(source, _file_type(gguf, precision), file, hparams=config, eager=True, use_temp_file=True)
    try:
        converter.write()
    finally:
        _close(converter.gguf_writer)


def _import_gguf(source, reader, folder, target, precision):
    import gguf
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_gguf_pytorch_utils import (
        TENSOR_PROCESSORS, TensorProcessor, get_gguf_hf_weights_map, load_gguf_checkpoint,
    )

    params = load_gguf_checkpoint(str(source), return_tensors=False)
    config = params["config"]
    arch = reader.get_field("general.architecture").contents()
    if arch not in GGUF_ARCHES:
        raise ValueError(f"Unsupported GGUF architecture {arch}.")
    config["tie_word_embeddings"] = not any(t.name == "output.weight" for t in reader.tensors)
    hf = AutoConfig.for_model(**config)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(hf, trust_remote_code=False)
    processor = TENSOR_PROCESSORS.get(arch, TensorProcessor)(config=config)
    mapping = get_gguf_hf_weights_map(model, processor)
    expected = model.state_dict()
    if config["tie_word_embeddings"]:
        expected.pop("lm_head.weight", None)
    config = json.loads(hf.to_json_string())
    config["architectures"] = [type(model).__name__]
    tokenizer = AutoTokenizer.from_pretrained(source.parent, gguf_file=source.name,
                                               local_files_only=True, trust_remote_code=False)
    tokenizer.save_pretrained(folder)

    def items():
        for i, tensor in enumerate(reader.tensors, 1):
            weights = gguf.dequantize(tensor.data, tensor.tensor_type)
            result = processor.process(weights=weights, name=tensor.name, tensor_key_mapping=mapping,
                                       parsed_parameters=params)
            key = mapping.get(result.name)
            if key not in expected or tuple(expected[key].shape) != result.weights.shape:
                raise ValueError(f"No compatible parameter for {tensor.name} in {arch}.")
            del expected[key]
            yield key, torch.from_numpy(np.array(result.weights, copy=True))
            _progress("Restoring GGUF weights", i, len(reader.tensors))
        if expected:
            raise ValueError(f"GGUF is missing {next(iter(expected))}.")

    _save_checkpoint(folder, config, items(), {}, target, precision, False)


def convert(source, folder, target, precision, native):
    from safetensors import safe_open

    _progress("Reading checkpoint", 0, 0)
    file = folder / "model.gguf"
    if source.is_file():
        reader = _reader(source)
        if target == "gguf":
            _rewrite_gguf(reader, file, precision)
        else:
            _import_gguf(source, reader, folder, target, precision)
        return
    config, shards, shapes, packed = _checkpoint(source)
    with ExitStack() as stack:
        handles = {p: stack.enter_context(safe_open(p, framework="pt")) for p in set(shards.values())}

        def read(key):
            return handles[shards[key]].get_tensor(key)

        def load(key):
            return _dense(key, read, packed)

        if target == "gguf":
            _export_gguf(source, file, config, shapes, load, precision)
            return
        for name in AUXILIARY:
            if (source / name).is_file():
                shutil.copyfile(source / name, folder / name)

        def items():
            for i, key in enumerate(shapes, 1):
                if target == "mlx" and key in packed and precision == f"{packed[key][0]}bit":
                    yield key, (read(key), read(key[:-7] + ".scales"), read(key[:-7] + ".biases"))
                else:
                    yield key, load(key)
                _progress("Converting weights", i, len(shapes))

        _save_checkpoint(folder, config, items(), packed, target, precision, native)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(4)
    src, dest, fmt, dtype, layout = sys.argv[1:]
    # Keep llama.cpp's spool on the drive checked in the preview.
    tempfile.tempdir = dest
    with torch.inference_mode():
        convert(Path(src), Path(dest), fmt, dtype, layout == "native")
