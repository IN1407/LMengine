"""Write GGUF using the pinned llama.cpp tokenizer and architecture converters."""
import argparse
import logging
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

from .checkpoint import Checkpoint

ROOT = Path(__file__).resolve().parents[1]
PACKED_ARCHES = {"llama", "qwen2", "qwen3", "gemma2", "gemma3", "phi3", "opt"}


def q1_blocks(words):
    """Reblock LittleBit negative-sign words as positive-sign ggml Q1_0 blocks."""
    from . import runtime_core
    rows, width_words = words.shape
    if runtime_core.native and rows and width_words:
        raw = runtime_core.native.q1_blocks(np.asarray(words, dtype="<u4").tobytes(), rows)
        return np.frombuffer(raw, dtype=np.uint8).reshape(rows, -1)
    n_blocks = (width_words + 3) // 4
    padded = np.zeros((rows, n_blocks * 4), dtype="<u4")
    padded[:, :width_words] = words
    bits = np.bitwise_not(padded).view(np.uint8).reshape(rows, n_blocks, 16)
    blocks = np.empty((rows, n_blocks, 18), dtype=np.uint8)
    blocks[:, :, 0] = 0     # little-endian float16 1.0
    blocks[:, :, 1] = 0x3c
    blocks[:, :, 2:] = bits
    return blocks.reshape(rows, -1)


def write_projection(model, checkpoint, prefix, gguf, torch):
    from .checkpoint import Factor

    factors = checkpoint.factors(prefix)
    out_features = len(factors[0].u1)
    # Run the original converter on row IDs to capture its naming and Q/K RoPE
    # permutation. Only the output-side factor and its scale change order.
    rows = torch.arange(out_features, dtype=torch.int64).reshape(-1, 1)
    original_name = prefix + ".weight"
    item = model.filter_tensors((original_name, lambda: rows))
    if item is None:
        raise ValueError(f"Packed projection excluded by this decoder: {prefix}")
    name, _ = item
    bid = next((int(p) for p in name.split(".") if p.isdecimal()), None)
    mapped = list(model.modify_tensors(rows, name, bid))
    if len(mapped) != 1:
        raise ValueError(f"{prefix} needs --format dense for this architecture")
    name, order_tensor = mapped[0]
    if not re.fullmatch(r"(?:blk\.\d+\.(?:attn_(?:q|k|v|qkv|output)|ffn_(?:up|down|gate))|opt_proj_(?:in|out))\.weight", name):
        raise ValueError(f"Unsupported packed projection {name}. Use --format dense.")
    order = order_tensor.numpy().reshape(-1)
    if not np.array_equal(np.sort(order), np.arange(out_features)):
        raise ValueError(f"{prefix} requires a transform other than a row permutation")
    base = name.removesuffix(".weight")
    writer = model.gguf_writer
    factor: Factor
    for i, factor in enumerate(factors):
        suffix = "_r" if i else ""
        for key, matrix in (("v", factor.v), ("u", factor.u[order])):
            writer.add_tensor(f"{base}.lb_{key}{suffix}", q1_blocks(matrix),
                              raw_dtype=gguf.GGMLQuantizationType.Q1_0)
        middle = factor.v1.astype(np.float32) * factor.u2.astype(np.float32)
        for key, scale in (("in", factor.v2), ("mid", middle), ("out", factor.u1[order])):
            writer.add_tensor(f"{base}.lb_{key}{suffix}", np.asarray(scale, dtype=np.float32))


def convert(source, output, *, packed=True, outtype="f16", use_temp_file=False, progress=None):
    import torch
    source = Path(source).resolve()
    output = Path(output).absolute()
    if output.suffix.lower() != ".gguf":
        raise ValueError("Output must have a .gguf extension")
    sys.path.insert(0, str(ROOT / "llama.cpp"))
    from conversion import ModelBase, ModelType, get_model_architecture, get_model_class
    from conversion.base import gguf

    checkpoint = Checkpoint(source)
    if not checkpoint.projections:
        raise ValueError("No LittleBit projections found in the checkpoint")
    hparams = ModelBase.load_hparams(source, is_mistral_format=False)
    upstream = get_model_class(get_model_architecture(hparams, ModelType.TEXT))
    arch = gguf.MODEL_ARCH_NAMES[upstream.model_arch]
    if packed and arch not in PACKED_ARCHES:
        raise ValueError(f"Packed GGUF is unsupported for {arch}. Use --format dense.")
    ftype = {"f32": gguf.LlamaFileType.ALL_F32, "bf16": gguf.LlamaFileType.MOSTLY_BF16,
             "f16": gguf.LlamaFileType.MOSTLY_F16}[outtype]

    class LittleBitConverter(upstream):
        model_arch = upstream.model_arch

        def index_tensors(self, remote_hf_model_id=None):
            generators = {}
            def add(name, loader):
                item = self.filter_tensors((name, loader))
                self._source_tensor_names[name] = item[0] if item else None
                if item is not None:
                    generators[item[0]] = item[1]

            for name in checkpoint.tensor_names:
                add(name, lambda n=name: torch.tensor(checkpoint.tensor(n)))
            if not packed:
                for prefix in checkpoint.projections:
                    add(prefix + ".weight", lambda p=prefix: torch.from_numpy(checkpoint.dense_weight(p)))
            return generators

        def prepare_tensors(self):
            if packed:
                self.gguf_writer.add_uint32("littlebit.format_version", 1)
                total = len(checkpoint.projections)
                for i, prefix in enumerate(checkpoint.projections,1):
                    write_projection(self, checkpoint, prefix, gguf, torch)
                    if progress:
                        progress("Packing trained factors",i,total)
                if progress:
                    progress("Writing packed GGUF",total,total)
            super().prepare_tensors()

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".littlebit-", dir=output.parent) as temp:
        staging = Path(temp) / output.name
        model = LittleBitConverter(source, ftype, staging, hparams=hparams, eager=True,
                                   use_temp_file=use_temp_file)
        try:
            with torch.inference_mode():
                model.write()
            os.replace(staging, output)
        finally:
            model.gguf_writer.close()
            if model.gguf_writer.temp_file is not None:
                model.gguf_writer.temp_file.close()
    return output


def main(argv):
    parser = argparse.ArgumentParser(prog="LMengine convert", description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="local Hugging Face LittleBit checkpoint directory")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--format", choices=("packed", "dense"), default="packed",
                        help="packed Q1_0 factors or a stock llama.cpp-compatible dense GGUF")
    parser.add_argument("--outtype", choices=("f16", "bf16", "f32"), default="f16",
                        help="precision for ordinary matrix weights and dense exports")
    parser.add_argument("--use-temp-file", action="store_true",
                        help="spool tensor data to disk to reduce peak memory")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(convert(args.checkpoint, args.output, packed=args.format == "packed",
                  outtype=args.outtype, use_temp_file=args.use_temp_file))
