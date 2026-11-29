"""Experimental Coconut-style latent feedback for selected MLX-LM decoder graphs.

The latent vector is the model's *final normalized* hidden state. Each latent
step feeds that vector as the next position's input embedding, using the same
KV cache as the prompt and subsequent ordinary tokens.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlx.core as mx

from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache


SUPPORTED_MODEL_TYPES = frozenset({"llama", "qwen2", "qwen3", "gpt2"})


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
    return model.model(input_ids, cache=cache, input_embeddings=input_embeddings)


def _logits(model, hidden):
    if model.model_type == "gpt2":
        return model.model.wte.as_linear(hidden)
    if model.args.tie_word_embeddings:
        return model.model.embed_tokens.as_linear(hidden)
    return model.lm_head(hidden)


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
