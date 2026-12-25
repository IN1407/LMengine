"""Experimental Coconut-style latent feedback for selected MLX-LM decoder graphs.

The latent vector is the model's *final normalized* hidden state. Each latent
step feeds that vector as the next position's input embedding, using the same
KV cache as the prompt and subsequent ordinary tokens.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import secrets
import threading
from pathlib import Path

import mlx.core as mx

from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache


from .modes import MLX_ARCHES as SUPPORTED_MODEL_TYPES, QWEN4


def _check_model(model):
    model_type = getattr(model, "model_type", None)
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"MLX latent feedback has no verified hidden-state path for {model_type!r}; "
            f"supported types: {', '.join(sorted(SUPPORTED_MODEL_TYPES))}"
        )
    if model_type == "qwen2" and getattr(model.model, "pipeline_size", 1) != 1:
        raise ValueError("MLX latent feedback does not support distributed Qwen2 pipelines")
    return model_type


def _gpt2_hidden(model, input_ids, cache, input_embeddings=None):
    """GPT-2's MLX graph has no embedding-injection argument; mirror its body."""
    body = model.model
    length = input_ids.shape[1]
    offset = cache[0].offset if cache else 0
    position_ids = mx.arange(length)[None, :] + offset
    token_embeds = body.wte(input_ids) if input_embeddings is None else input_embeddings
    hidden = token_embeds + body.wpe(position_ids)
    mask = create_attention_mask(hidden, cache[0] if cache else None)
    for layer, layer_cache in zip(body.h, cache or [None] * len(body.h)):
        hidden = layer(hidden, mask, cache=layer_cache)
    return body.ln_f(hidden)


def _hidden(model, input_ids, cache, input_embeddings=None):
    if model.model_type == "gpt2":
        return _gpt2_hidden(model, input_ids, cache, input_embeddings)
    if model.model_type in QWEN4:
        from .mlx_qwen4 import hidden
        return hidden(model, input_ids, cache, input_embeddings)
    return model.model(input_ids, cache=cache, input_embeddings=input_embeddings)


def _head(model):
    if model.model_type == "gpt2":
        return model.model.wte
    return model.model.embed_tokens if model.args.tie_word_embeddings else model.lm_head


def _logits(model, hidden):
    head = _head(model)
    return head.as_linear(hidden) if hasattr(head, "as_linear") else head(hidden)


def recurrent_hidden(model, input_ids, plan, state=None, batch_size=256):
    """Share weights, never cache objects. Latent vectors advance all passes once."""
    _check_model(model)
    fresh = state is None
    caches = [make_prompt_cache(model) for _ in range(plan.passes)] if fresh else state
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0 or batch_size < 1:
        raise ValueError("Expected a nonempty batch of one sequence")
    for start in range(0, input_ids.shape[1], batch_size):
        ids = input_ids[:, start:start + batch_size]
        hidden = None
        for cache in caches:
            hidden = _hidden(model, ids, cache, input_embeddings=hidden)
        mx.eval(hidden)
    if fresh:
        boundary = model.args.eos_token_id if model.model_type in QWEN4 else 0
        dummy = mx.full((1, 1), boundary[0] if isinstance(boundary, list) else boundary, dtype=input_ids.dtype)
        for _ in range(plan.latent_steps):
            hidden = hidden[:, -1:, :]
            for cache in caches:
                hidden = _hidden(model, dummy, cache, input_embeddings=hidden)
            mx.eval(hidden)
    return hidden, caches


def recurrent_forward(model, input_ids, plan, state=None, batch_size=256):
    hidden, caches = recurrent_hidden(model, input_ids, plan, state, batch_size)
    scores = _logits(model, hidden[:, -1:, :])
    mx.eval(scores)
    return scores, caches


def load_decoder(path, overlay=None):
    import json
    from mlx_lm import utils as lm_utils
    from . import mlx_backend

    config = json.loads((path / "config.json").read_text())
    token_options = {"trust_remote_code": False, "local_files_only": True}
    if config.get("model_type") in QWEN4:
        from .mlx_qwen4 import load_text
        model = load_text(path, config)
        tokenizer = lm_utils.load_tokenizer(path, token_options, eos_token_ids=config.get("eos_token_id"))
    elif overlay:
        model, tokenizer = lm_utils.load(path, lazy=True, tokenizer_config=token_options, trust_remote_code=False)
    else:
        model, tokenizer = mlx_backend.load(path, tokenizer_config=token_options)
    model = getattr(model, "language_model", model)
    _check_model(model)
    if overlay:
        from .overlays import install
        install(model, overlay)
    if overlay or config.get("model_type") in QWEN4:
        mlx_backend.materialize_weights(model)
    return model, tokenizer, config.get("text_config", config)


def serve_modes(args, plan):
    from mlx_lm.sample_utils import make_logits_processors, apply_top_p, apply_min_p, apply_top_k
    from .reference import ReferenceEngine, serve_engine

    class MLXEngine(ReferenceEngine):
        def generate(self, ids, **kwargs):
            # One Metal execution thread owns the model. A request submits one
            # step at a time, so a slow client never holds the compute thread.
            steps = self._steps(ids, **kwargs)
            try:
                while (token := compute.submit(next, steps, None).result()) is not None:
                    yield token
            finally:
                compute.submit(steps.close).result()

        def _steps(self, ids, *, max_tokens, temperature, top_p, top_k, min_p,
                   repeat_penalty, repeat_last_n, presence_penalty, frequency_penalty,
                   seed, eos_token_ids):
            key = mx.random.key(seed if seed is not None and seed >= 0 else secrets.randbits(32))
            window = self.ctx if repeat_last_n == -1 else repeat_last_n
            processors = make_logits_processors(
                repetition_penalty=repeat_penalty if repeat_penalty not in (0, 1) else None,
                presence_penalty=presence_penalty or None, frequency_penalty=frequency_penalty or None,
                repetition_context_size=window, presence_context_size=window,
                frequency_context_size=window) if window else []
            history = list(ids)
            cache = None
            tokens = mx.array([history], dtype=mx.int32)
            for _ in range(max_tokens):
                scores, cache = recurrent_forward(self.model, tokens, self.plan, cache, args.prefill_step_size)
                logits = scores[:, -1, :].astype(mx.float32)
                if not mx.all(mx.isfinite(logits)).item():
                    raise ValueError("Model returned invalid token scores")
                for processor in processors:
                    logits = processor(mx.array(history[-window:]), logits)
                if temperature == 0:
                    token = mx.argmax(logits, axis=-1)
                else:
                    probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                    if 0 < top_p < 1:
                        probs = apply_top_p(probs, top_p)
                    if min_p > 0:
                        probs = apply_min_p(probs, min_p)
                    if 0 < top_k < self.model.args.vocab_size:
                        probs = apply_top_k(probs, top_k)
                    key, sample_key = mx.random.split(key)
                    token = mx.random.categorical(probs * (1.0 / temperature), key=sample_key)
                ident = int(token.item())
                yield ident
                if ident in eos_token_ids:
                    break
                history.append(ident)
                tokens = token.astype(mx.int32).reshape(1, 1)

    model, tokenizer, config = load_decoder(args.model, args.overlay)
    if getattr(args, "retrained", None):
        from .retrain import MLXHead, read_patch
        head = MLXHead(model)
        head.apply(*read_patch(args.retrained, head.vocab))
    native_ctx = config.get("max_position_embeddings") or config.get("n_positions") or args.ctx_size
    engine = MLXEngine(model, None, tokenizer, args.alias or args.model.name, min(args.ctx_size, native_ctx))
    engine.plan = plan
    engine.lock = threading.BoundedSemaphore(2)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-decode") as compute:
        serve_engine(engine, args)


def latent_forward(model, input_ids, steps, start_id=None, end_id=None):
    """Return ``(logits, cache, trace)`` after prompt and latent positions.

    ``trace`` contains one normalized hidden state for each latent position.
    ``logits`` predict the first ordinary token after the optional end marker.
    A fresh cache is created for every call, so conversations cannot share state.
    """
    _check_model(model)
    if len(input_ids.shape) != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must have shape [1, nonempty sequence]")
    if not isinstance(steps, int) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    vocab_size = model.args.vocab_size
    for name, marker in (("start_id", start_id), ("end_id", end_id)):
        if marker is not None and (not isinstance(marker, int) or marker < 0 or marker >= vocab_size):
            raise ValueError(f"{name} must be a token ID in [0, {vocab_size})")

    cache = make_prompt_cache(model)
    hidden = _hidden(model, input_ids, cache)
    mx.eval(hidden)
    if steps > 0 and start_id is not None:
        hidden = _hidden(model, mx.array([[start_id]], dtype=input_ids.dtype), cache)
        mx.eval(hidden)

    trace = []
    dummy_id = mx.zeros((1, 1), dtype=input_ids.dtype)
    for _ in range(steps):
        hidden = _hidden(model, dummy_id, cache, input_embeddings=hidden[:, -1:, :])
        mx.eval(hidden)
        trace.append(hidden)

    if steps > 0 and end_id is not None:
        hidden = _hidden(model, mx.array([[end_id]], dtype=input_ids.dtype), cache)
        mx.eval(hidden)
    logits = _logits(model, hidden[:, -1:, :])
    mx.eval(logits)
    return logits, cache, tuple(trace)


def generate_tokens(model, input_ids, steps, max_new_tokens, start_id=None, end_id=None,
                    *, eos_token_ids=()):
    """Greedy ordinary-token generation after the latent phase."""
    if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    logits, cache, trace = latent_forward(model, input_ids, steps, start_id, end_id)
    tokens = []
    eos = {int(token_id) for token_id in eos_token_ids}
    for index in range(max_new_tokens):
        token = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32).reshape(1, 1)
        mx.eval(token)
        tokens.append(token)
        if int(token[0, 0]) in eos or index + 1 == max_new_tokens:
            break
        hidden = _hidden(model, token, cache)
        logits = _logits(model, hidden[:, -1:, :])
        mx.eval(logits)
    if tokens:
        return mx.concatenate(tokens, axis=1), cache, trace
    return mx.zeros((1, 0), dtype=mx.int32), cache, trace


def _load_local(path):
    from mlx_lm import utils as lm_utils
    from .checkpoint import Checkpoint

    path = Path(path).expanduser()
    if not path.is_dir():
        raise ValueError("--model must be a local model directory")
    try:
        Checkpoint(path)
    except (ValueError, FileNotFoundError) as error:
        if isinstance(error, ValueError) and not str(error).startswith("No LittleBit factors in "):
            raise
        return lm_utils.load(path)
    from .mlx_backend import load as load_littlebit
    return load_littlebit(path)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="LMengine mlx-latent", description="Experimental MLX Coconut latent feedback")
    parser.add_argument("--model", required=True, help="Local MLX-LM or LittleBit model directory")
    parser.add_argument("--latent-steps", type=int, required=True)
    parser.add_argument("--start-token-id", type=int)
    parser.add_argument("--end-token-id", type=int)
    parser.add_argument("--experimental-no-markers", action="store_true")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args(argv)
    if not args.experimental_no_markers and (
        args.start_token_id is None or args.end_token_id is None
    ):
        parser.error("--start-token-id and --end-token-id are required unless --experimental-no-markers is set")
    if args.latent_steps < 0 or args.latent_steps > 1024 or args.max_tokens < 0:
        parser.error("--latent-steps must be in [0, 1024] and --max-tokens must be nonnegative")
    model, tokenizer = _load_local(args.model)
    _check_model(model)
    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        parser.error("--prompt encoded to no tokens")
    eos_id = tokenizer.eos_token_id
    eos_ids = () if eos_id is None else (eos_id if isinstance(eos_id, (tuple, list)) else (eos_id,))
    generated, _, _ = generate_tokens(
        model, mx.array([prompt_ids], dtype=mx.int32), args.latent_steps,
        args.max_tokens, args.start_token_id, args.end_token_id, eos_token_ids=eos_ids,
    )
    print(tokenizer.decode(generated[0].tolist()), end="", flush=True)


if __name__ == "__main__":
    main()
