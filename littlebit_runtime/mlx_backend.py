"""Packed LittleBit inference on Apple GPUs, using the MLX-LM generation stack."""

import argparse
import importlib
import json
import os
import sys
import time
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten


def materialize_weights(model):
    """Report completed parameter bytes, independent of process RSS on Metal."""
    if os.environ.get("LITTLEBIT_REPORT_MEMORY") != "1":
        mx.eval(model.parameters())
        return
    arrays = {id(a): a for _, a in tree_flatten(model.parameters())}
    total = sum(a.nbytes for a in arrays.values())
    done = pending = 0
    batch = []
    print(f"littlebit_loading=0/{total}", file=sys.stderr, flush=True)
    for array in arrays.values():
        batch.append(array)
        pending += array.nbytes
        if pending >= max(128 << 20, total // 64) or done + pending == total:
            mx.eval(batch)
            done += pending
            print(f"littlebit_loading={done}/{total}", file=sys.stderr, flush=True)
            batch, pending = [], 0
    print(f"littlebit_model_bytes={total}", file=sys.stderr, flush=True)


@lru_cache(maxsize=2)
def _sign_kernel(routed):
    bank = "size_t(experts[token]) * N" if routed else "0"
    return mx.fast.metal_kernel(
        name="littlebit_switch_mm" if routed else "littlebit_sign_mm",
        input_names=["x", "signs", "experts"] if routed else ["x", "signs"],
        output_names=["out"],
        source="""
            // One SIMD group computes one output element. All lanes read
            // the same packed word and adjacent input activations.
            uint lane = thread_position_in_grid.x;
            uint row = thread_position_in_grid.y;
            uint token = thread_position_in_grid.z;
            auto words = signs + (BANK_OFFSET + size_t(row)) * ((K + 31) / 32);
            auto values = x + size_t(token) * K;
            float total = 0.0f;
            for (uint col = lane; col < K; col += 32) {
                float value = static_cast<float>(values[col]);
                total += ((words[col / 32] >> lane) & 1u) ? -value : value;
            }
            total = simd_sum(total);
            if (lane == 0) out[size_t(token) * N + row] = T(total);
        """.replace("BANK_OFFSET", bank),
    )


def sign_matmul(x, signs, indices=None):
    """Compute x @ signs.T while consuming one bit per stored weight."""
    cols = x.shape[-1]
    rows, words = signs.shape[-2:]
    if indices is not None and (signs.ndim != 3 or indices.size != x.size // cols):
        raise ValueError("Expected one expert index per input vector.")
    if signs.dtype != mx.uint32 or words != (cols + 31) // 32:
        raise ValueError("Packed matrix needs uint32 words matching the input width")
    shape = (*x.shape[:-1], rows)
    return _sign_kernel(indices is not None)(
        inputs=[x, signs] if indices is None else [x, signs, indices],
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

    def __call__(self, x, indices=None):
        def scale(values):
            return values if indices is None else mx.expand_dims(values[indices], -2)

        hidden = sign_matmul(x * scale(self.input_scale), self.v, indices)
        return sign_matmul(hidden * scale(self.rank_scale), self.u, indices) * scale(self.output_scale)


class PackedLinear(nn.Module):
    def __init__(self, factors, expected_shape, dtype):
        super().__init__()
        if not factors:
            raise ValueError("LittleBit projection is missing its main factors")
        for factor in factors:
            actual_shape = (*factor.u1.shape, factor.v2.shape[-1])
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


class PackedSwitchLinear(PackedLinear):
    """Read routed signs in place for both sorted prefill and token decoding."""

    def __call__(self, x, indices, sorted_indices=False):
        # The router supplies one index per output vector. Index the small
        # scales only, leaving the packed matrices shared across all tokens.
        indices = mx.clip(indices, 0, self.factors[0].u.shape[0] - 1).astype(mx.uint32)
        y = self.factors[0](x, indices)
        for residual in self.factors[1:]:
            y = y + residual(x, indices)
        if "bias" in self:
            y = y + mx.expand_dims(self.bias[indices], -2)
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
    # Import only for text models. mlx_lm.utils resets the process file
    # limits on import, including when a vision worker only needs progress.
    from mlx_lm import utils as lm_utils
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
    materialize_weights(model)
    return model, config


def load(path, tokenizer_path=None, *, tokenizer_config=None, return_config=False):
    """Return the model and an MLX-LM tokenizer for stream_generate/generate."""
    from mlx_lm import utils as lm_utils

    try:
        model, config = load_model(path)
    except (ValueError, FileNotFoundError) as error:
        ordinary_shards = (isinstance(error, FileNotFoundError) and
                           str(error).startswith("No model.safetensors, PyTorch weights or HF shard index in ") and
                           any(Path(path).glob("model-*.safetensors")))
        if not ordinary_shards and not str(error).startswith("No LittleBit factors in "):
            raise
        model, tokenizer, config = lm_utils.load(path, lazy=True, tokenizer_config=tokenizer_config,
                                               return_config=True, trust_remote_code=False)
        if tokenizer_path is not None:
            tokenizer = lm_utils.load_tokenizer(tokenizer_path, tokenizer_config,
                                               eos_token_ids=config.get("eos_token_id"))
        materialize_weights(model)
        return (model, tokenizer, config) if return_config else (model, tokenizer)
    tokenizer = lm_utils.load_tokenizer(
        tokenizer_path or path, tokenizer_config, eos_token_ids=config.get("eos_token_id")
    )
    return (model, tokenizer, config) if return_config else (model, tokenizer)


def _serve_configured_model(server, stack, model_path, ctx_size=None):
    """Resolve API model IDs to the active checkpoint without unloading it."""
    model_id = Path(model_path).resolve().name
    aliases = {model_id, str(model_path), str(Path(model_path).resolve()), "default_model"}

    class Provider(server.ModelProvider):
        def load(self, model_path, adapter_path=None, draft_model_path=None):
            if model_path not in aliases:
                raise ValueError(f"Unknown model {model_path!r}. The available model is {model_id!r}")
            return super().load("default_model", adapter_path, draft_model_path)

    def list_models(handler):
        if handler.response_generator.model_provider.tokenizer is None:
            body = {"error": {"message": "Model is still loading"}}
            payload = json.dumps(body).encode()
            handler._set_completion_headers(503)
            handler.send_header("Content-Length", str(len(payload)))
            handler.end_headers()
            handler.wfile.write(payload)
            return
        route = unquote(urlsplit(handler.path).path)
        entry = {"id": model_id, "object": "model", "created": handler.created}
        if route.rstrip("/") == "/v1/models":
            status, body = 200, {"object": "list", "data": [entry]}
        elif route.removeprefix("/v1/models/") in aliases:
            status, body = 200, entry
        else:
            status, body = 404, {"error": "Unknown model"}
        payload = json.dumps(body).encode()
        handler._set_completion_headers(status)
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    stack.callback(setattr, server, "ModelProvider", server.ModelProvider)
    stack.callback(setattr, server.APIHandler, "handle_models_request", server.APIHandler.handle_models_request)
    server.ModelProvider = Provider
    server.APIHandler.handle_models_request = list_models

    # Capture the actual prompt IDs and sampled IDs on the request thread.
    # This includes EOS and control tokens removed by MLX's display parser.
    import threading
    from .chat_format import raw_trace
    from .parameters import truncate_messages
    from .reference import generation_timings
    trace_state = threading.local()
    original_generate = server.ResponseGenerator.generate
    original_response = server.APIHandler.generate_response
    original_handle_completion = server.APIHandler.handle_completion

    def count_prompt_tokens(handler, messages):
        import time
        provider = handler.response_generator.model_provider
        deadline = time.monotonic() + 60.0
        while provider.tokenizer is None and time.monotonic() < deadline:
            if not handler.response_generator.generation_available():
                raise ValueError("Model worker stopped before tokenizer finished loading")
            time.sleep(0.05)
        tokenizer = provider.tokenizer
        if tokenizer is None:
            raise ValueError("Model tokenizer is still loading; retry shortly")
        tools = handler.body.get("tools")
        if tools and not getattr(tokenizer, "has_tool_calling", False):
            raise ValueError("This MLX tokenizer has no supported function tool format")
        if getattr(tokenizer, "has_chat_template", bool(getattr(tokenizer, "chat_template", None))):
            from jinja2 import TemplateError
            from .tool_calls import messages_for_chat
            cli_tpl = dict(getattr(provider.cli_args, "chat_template_args", None) or {})
            req_tpl = handler.body.get("chat_template_kwargs")
            if isinstance(req_tpl, dict):
                cli_tpl.update(req_tpl)
            try:
                ids = tokenizer.apply_chat_template(messages_for_chat(messages, render=True),
                    tools=tools, add_generation_prompt=True, tokenize=True, **cli_tpl)
            except TemplateError as error:
                raise ValueError(f"The model's chat template rejected these messages: {error}") from error
            return len(ids)
        return len(tokenizer.encode(server.convert_chat(messages, None)))

    def send_json_error(handler, status, message):
        payload = json.dumps({"error": {"message": str(message)}}).encode()
        handler._set_completion_headers(status)
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    def guarded_handle_completion(handler, request, stop_words):
        if getattr(request, "request_type", None) == "chat" and isinstance(getattr(request, "messages", None), list):
            body = getattr(handler, "body", {}) or {}
            limit_ctx = body.get("session_ctx", ctx_size)
            if limit_ctx is not None and (type(limit_ctx) is not int or limit_ctx < 1 or
                                          (ctx_size and limit_ctx > ctx_size)):
                return send_json_error(handler, 400, "Invalid session context window")
            max_input = body.get("max_input_tokens")
            overflow = body.get("overflow_policy", "error")
            if max_input is not None and (type(max_input) is not int or max_input < 1):
                send_json_error(handler, 400, "max_input_tokens must be a positive integer")
                return
            if overflow not in ("error", "truncate"):
                send_json_error(handler, 400, "overflow_policy must be 'error' or 'truncate'")
                return
            check_needed = max_input is not None or limit_ctx is not None or overflow == "truncate" or body.get("tools")
            if check_needed:
                try:
                    prompt_tokens = count_prompt_tokens(handler, request.messages)
                    limit = None
                    if overflow == "truncate":
                        if max_input is not None and limit_ctx is not None:
                            limit = min(max_input, max(1, limit_ctx - 1))
                        elif max_input is not None:
                            limit = max_input
                        elif limit_ctx is not None:
                            raw_max = int(handler.max_tokens)
                            reserve = (max(1, min(512, limit_ctx // 4)) if raw_max >= limit_ctx
                                       else min(raw_max, max(1, limit_ctx - 1)))
                            limit = max(1, limit_ctx - reserve)
                        if limit is not None and prompt_tokens > limit:
                            kept, _, prompt_tokens = truncate_messages(
                                request.messages,
                                lambda msgs: count_prompt_tokens(handler, msgs),
                                limit,
                            )
                            request.messages = kept
                    else:
                        if max_input is not None and prompt_tokens > max_input:
                            raise ValueError(
                                f"Prompt uses {prompt_tokens} tokens, exceeding max_input_tokens ({max_input}). "
                                f"Shorten the prompt or switch overflow_policy to 'truncate'."
                            )
                    if limit_ctx is not None:
                        if prompt_tokens >= limit_ctx:
                            raise ValueError(
                                f"Prompt uses {prompt_tokens} tokens, reaching or exceeding context_length ({limit_ctx})."
                            )
                        remaining = max(1, limit_ctx - prompt_tokens)
                        if handler.max_tokens > remaining:
                            handler.max_tokens = remaining
                except ValueError as error:
                    send_json_error(handler, 400, error)
                    return
        return original_handle_completion(handler, request, stop_words)

    def traced_generate(generator, *args, **kwargs):
        trace_state.raw = None
        trace_state.first_output = None
        trace_state.timings = None
        ctx, responses = original_generate(generator, *args, **kwargs)
        tokenizer = generator.model_provider.tokenizer
        def tracked():
            tokens = []
            first = None
            for response in responses:
                now = time.perf_counter()
                if first is None:
                    first = now
                    trace_state.first_output = time.time_ns() // 1_000_000
                tokens.append(response.token)
                trace_state.timings = generation_timings(len(ctx.prompt), len(tokens), first, now)
                yield response
            trace_state.raw = raw_trace(tokenizer, ctx.prompt, tokens)
        return ctx, tracked()

    def traced_response(handler, *args, **kwargs):
        result = original_response(handler, *args, **kwargs)
        finish = kwargs.get("finish_reason", args[1] if len(args) > 1 else None)
        raw = getattr(trace_state, "raw", None)
        if handler.body.get("include_raw") and getattr(trace_state, "timings", None):
            result.setdefault("timings", {}).update(trace_state.timings)
        if finish is not None and not handler.body.get("stream") and getattr(trace_state, "first_output", None):
            result.setdefault("timings", {})["first_output_unix_ms"] = trace_state.first_output
        if handler.body.get("include_raw") and finish is not None and raw is not None:
            result["raw"] = raw
        return result

    stack.callback(setattr, server.ResponseGenerator, "generate", original_generate)
    stack.callback(setattr, server.APIHandler, "generate_response", original_response)
    stack.callback(setattr, server.APIHandler, "handle_completion", original_handle_completion)
    server.ResponseGenerator.generate = traced_generate
    server.APIHandler.generate_response = traced_response
    server.APIHandler.handle_completion = guarded_handle_completion


def _run_mlx_command(command, argv):
    """Run the upstream CLI with the primary model loaded by our packed reader."""
    module = importlib.import_module(f"mlx_lm.{command}")
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("--tokenizer", help="Alternate tokenizer directory or Hugging Face ID")
    options.add_argument("--ctx-size", type=int, help="Maximum total context tokens")
    args, forwarded = options.parse_known_args(argv)
    if args.ctx_size is not None and args.ctx_size < 1:
        options.error("--ctx-size must be a positive integer")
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
            _serve_configured_model(module, stack, paths.model, ctx_size=args.ctx_size)
        module.load = load_for_command
        sys.argv = [f"LMengine mlx-{command}", *forwarded]
        if any(flag in forwarded for flag in ("-h", "--help")):
            print("LMengine accepts --model LOCAL_CHECKPOINT and an optional --tokenizer PATH_OR_ID.")
        module.main()


def generate_main(argv=None):
    _run_mlx_command("generate", sys.argv[1:] if argv is None else argv)


def server_main(argv=None):
    _run_mlx_command("server", sys.argv[1:] if argv is None else argv)
