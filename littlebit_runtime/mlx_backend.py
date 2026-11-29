"""Packed LittleBit inference on Apple GPUs, using the MLX-LM generation stack."""

import argparse
import importlib
import json
import os
import sys
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import utils as lm_utils


@lru_cache(maxsize=1)
def _sign_kernel():
    return mx.fast.metal_kernel(
        name="littlebit_sign_mm",
        input_names=["x", "signs"],
        output_names=["out"],
        source="""
            // One SIMD group computes one output element. All lanes read
            // the same packed word and adjacent input activations.
            uint lane = thread_position_in_grid.x;
            uint row = thread_position_in_grid.y;
            uint token = thread_position_in_grid.z;
            auto words = signs + size_t(row) * ((K + 31) / 32);
            auto values = x + size_t(token) * K;
            float total = 0.0f;
            for (uint col = lane; col < K; col += 32) {
                float value = static_cast<float>(values[col]);
                total += ((words[col / 32] >> lane) & 1u) ? -value : value;
            }
            total = simd_sum(total);
            if (lane == 0) out[size_t(token) * N + row] = T(total);
        """,
    )


def sign_matmul(x, signs):
    """Compute x @ signs.T while consuming one bit per stored weight."""
    cols = x.shape[-1]
    rows, words = signs.shape
    if signs.dtype != mx.uint32 or words != (cols + 31) // 32:
        raise ValueError("Packed matrix needs uint32 words matching the input width")
    shape = (*x.shape[:-1], rows)
    return _sign_kernel()(
        inputs=[x, signs],
        template=[("T", x.dtype), ("K", cols), ("N", rows)],
        grid=(32, rows, x.size // cols),
        threadgroup=(32, min(8, rows), 1),
        output_shapes=[shape],
        output_dtypes=[x.dtype],
    )[0]


class BinaryFactors(nn.Module):
    def __init__(self, factor, dtype):
        super().__init__()
        self.u = mx.array(factor.u)
        self.v = mx.array(factor.v)
        self.input_scale = mx.array(factor.v2, dtype=dtype)
        self.rank_scale = mx.array(factor.v1, dtype=dtype) * mx.array(factor.u2, dtype=dtype)
        self.output_scale = mx.array(factor.u1, dtype=dtype)

    def __call__(self, x):
        hidden = sign_matmul(x * self.input_scale, self.v)
        return sign_matmul(hidden * self.rank_scale, self.u) * self.output_scale


class PackedLinear(nn.Module):
    def __init__(self, factors, expected_shape, dtype):
        super().__init__()
        if not factors:
            raise ValueError("LittleBit projection is missing its main factors")
        for factor in factors:
            actual_shape = (factor.u1.size, factor.v2.size)
            if actual_shape != expected_shape:
                raise ValueError(f"Projection shape {actual_shape} differs from model shape {expected_shape}")
        self.factors = [BinaryFactors(factor, dtype) for factor in factors]

    def __call__(self, x):
        y = self.factors[0](x)
        for residual in self.factors[1:]:
            y = y + residual(x)
        if "bias" in self:
            y = y + self.bias
        return y


class _SplitQKV(nn.Module):
    """Phi uses a fused consumer; Samsung serializes separate Q, K, V."""

    def __init__(self, attn, input_width):
        super().__init__()
        self.q_proj = nn.Linear(input_width, attn.n_heads * attn.head_dim, bias=False)
        self.k_proj = nn.Linear(input_width, attn.n_kv_heads * attn.head_dim, bias=False)
        self.v_proj = nn.Linear(input_width, attn.n_kv_heads * attn.head_dim, bias=False)

    def __call__(self, x):
        return mx.concatenate([self.q_proj(x), self.k_proj(x), self.v_proj(x)], axis=-1)


def load_model(path):
    """Load a local LittleBit checkpoint, strictly checking model parameters."""
    from .checkpoint import Checkpoint

    if not mx.metal.is_available():
        raise RuntimeError("Packed MLX inference requires an Apple GPU with Metal")
    checkpoint = Checkpoint(path)
    config = lm_utils.load_config(Path(path))
    if config["model_type"] == "opt":
        from .mlx_opt import Model, ModelArgs
    else:
        Model, ModelArgs = lm_utils._get_classes(config)
    model = Model(ModelArgs.from_dict(config))

    aliases = {}
    if config["model_type"] == "phi3":
        for index, layer in enumerate(model.layers):
            attn = layer.self_attn
            prefix = f"model.layers.{index}.self_attn."
            if prefix + "q_proj" in checkpoint.projections:
                attn.qkv_proj = _SplitQKV(attn, attn.qkv_proj.weight.shape[-1])
                for proj in ("q_proj", "k_proj", "v_proj"):
                    aliases[prefix + proj] = prefix + "qkv_proj." + proj

    modules = dict(model.named_modules())
    replacements = []
    weights = {}
    for name in checkpoint.projections:
        target = aliases.get(name, name)
        layer = modules.get(target)
        if not isinstance(layer, nn.Linear):
            raise ValueError(f"MLX model {config['model_type']!r} has no matching linear layer for {name}")
        scale_dtype = checkpoint.dtype(name + ".v1")
        dtype = {"BF16": mx.bfloat16, "F16": mx.float16, "F32": mx.float32, "F64": mx.float32}[scale_dtype]
        packed = PackedLinear(checkpoint.factors(name), layer.weight.shape, dtype)
        if "bias" in layer:
            packed.bias = layer.bias
        replacements.append((target, packed))
        for key, value in tree_flatten(packed.parameters()):
            if key != "bias":
                weights[target + "." + key] = value
    model.update_modules(tree_unflatten(replacements))

    for name in checkpoint.tensor_names:
        if config["model_type"] == "gemma2" and name == "lm_head.weight":
            # MLX Gemma 2 implements the tied output directly via the embedding.
            continue
        tensor = mx.array(checkpoint.tensor(name, bf16_bits=True))
        if checkpoint.dtype(name) == "BF16":
            tensor = tensor.view(mx.bfloat16)
        prefix, _, leaf = name.rpartition(".")
        weights[aliases.get(prefix, prefix) + "." + leaf if prefix else leaf] = tensor
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)
    model.load_weights(list(weights.items()))
    model.eval()
    mx.eval(model.parameters())
    if os.environ.get("LITTLEBIT_REPORT_MEMORY") == "1":
        arrays = {id(a): a for _, a in tree_flatten(model.parameters())}
        print(f"littlebit_model_bytes={sum(a.nbytes for a in arrays.values())}", file=sys.stderr, flush=True)
    return model, config


def load(path, tokenizer_path=None, *, tokenizer_config=None, return_config=False):
    """Return the model and an MLX-LM tokenizer for stream_generate/generate."""
    try:
        model, config = load_model(path)
    except (ValueError, FileNotFoundError) as error:
        ordinary_shards = (isinstance(error, FileNotFoundError) and
                           str(error).startswith("No model.safetensors, PyTorch weights or HF shard index in ") and
                           any(Path(path).glob("model-*.safetensors")))
        if not ordinary_shards and not str(error).startswith("No LittleBit factors in "):
            raise
        model, tokenizer, config = lm_utils.load(path, tokenizer_config=tokenizer_config,
                                               return_config=True, trust_remote_code=False)
        if tokenizer_path is not None:
            tokenizer = lm_utils.load_tokenizer(tokenizer_path, tokenizer_config,
                                               eos_token_ids=config.get("eos_token_id"))
        if os.environ.get("LITTLEBIT_REPORT_MEMORY") == "1":
            arrays = {id(a): a for _, a in tree_flatten(model.parameters())}
            print(f"littlebit_model_bytes={sum(a.nbytes for a in arrays.values())}", file=sys.stderr, flush=True)
        return (model, tokenizer, config) if return_config else (model, tokenizer)
    tokenizer = lm_utils.load_tokenizer(
        tokenizer_path or path, tokenizer_config, eos_token_ids=config.get("eos_token_id")
    )
    return (model, tokenizer, config) if return_config else (model, tokenizer)


def _serve_configured_model(server, stack, model_path):
    """Resolve API model IDs to the active checkpoint without unloading it."""
    model_id = Path(model_path).resolve().name
    aliases = {model_id, str(model_path), str(Path(model_path).resolve()), "default_model"}

    class Provider(server.ModelProvider):
        def load(self, model_path, adapter_path=None, draft_model_path=None):
            if model_path not in aliases:
                raise ValueError(f"Unknown model {model_path!r}. The available model is {model_id!r}")
            return super().load("default_model", adapter_path, draft_model_path)

    def list_models(handler):
        route = unquote(urlsplit(handler.path).path)
        entry = {"id": model_id, "object": "model", "created": handler.created}
        if route.rstrip("/") == "/v1/models":
            status, body = 200, {"object": "list", "data": [entry]}
        elif route.removeprefix("/v1/models/") in aliases:
            status, body = 200, entry
        else:
            status, body = 404, {"error": "Unknown model"}
        handler._set_completion_headers(status)
        handler.end_headers()
        handler.wfile.write(json.dumps(body).encode())

    stack.callback(setattr, server, "ModelProvider", server.ModelProvider)
    stack.callback(setattr, server.APIHandler, "handle_models_request", server.APIHandler.handle_models_request)
    server.ModelProvider = Provider
    server.APIHandler.handle_models_request = list_models


def _run_mlx_command(command, argv):
    """Run the upstream CLI with the primary model loaded by our packed reader."""
    module = importlib.import_module(f"mlx_lm.{command}")
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("--tokenizer", help="Alternate tokenizer directory or Hugging Face ID")
    args, forwarded = options.parse_known_args(argv)
    model_option = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    model_option.add_argument("--model")
    model_option.add_argument("--draft-model")
    paths, _ = model_option.parse_known_args(forwarded)
    if not paths.model and not any(flag in forwarded for flag in ("-h", "--help")):
        options.error("--model must name a local LittleBit checkpoint directory")
    original_load = module.load

    def load_for_command(path, *, tokenizer_config=None, model_config=None, adapter_path=None,
                         return_config=False, trust_remote_code=False):
        if str(path) != paths.model:
            if str(path) == paths.draft_model:
                return original_load(path, trust_remote_code=trust_remote_code, return_config=return_config)
            raise ValueError(f"Select the configured model {paths.model!r}")
        if adapter_path or (model_config or {}).get("quantize_activations"):
            raise ValueError("MLX packed projections do not support MLX-LM LoRA or activation quantization")
        return load(path, args.tokenizer, tokenizer_config=tokenizer_config, return_config=return_config)

    with ExitStack() as stack:
        stack.callback(setattr, module, "load", original_load)
        stack.callback(setattr, sys, "argv", sys.argv)
        if command == "server" and paths.model:
            _serve_configured_model(module, stack, paths.model)
        module.load = load_for_command
        sys.argv = [f"LMengine mlx-{command}", *forwarded]
        if any(flag in forwarded for flag in ("-h", "--help")):
            print("LMengine accepts --model LOCAL_CHECKPOINT and an optional --tokenizer PATH_OR_ID.")
        module.main()


def generate_main(argv=None):
    _run_mlx_command("generate", sys.argv[1:] if argv is None else argv)


def server_main(argv=None):
    _run_mlx_command("server", sys.argv[1:] if argv is None else argv)
