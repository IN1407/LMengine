"""Latent feedback keeps the same model graph and advances one KV position."""

import numpy as np
import pytest
import mlx.core as mx

from mlx_lm.models import gpt2, llama, qwen2, qwen3
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.base import create_attention_mask

from littlebit_runtime.mlx_latent import (
    generate_tokens, latent_forward,
)


def make_model(model_type):
    mx.random.seed(19)
    if model_type == "llama":
        args = llama.ModelArgs(
            model_type=model_type, hidden_size=32, num_hidden_layers=2,
            intermediate_size=64, num_attention_heads=4, rms_norm_eps=1e-5,
            vocab_size=32,
        )
        return llama.Model(args)
    if model_type == "qwen2":
        args = qwen2.ModelArgs(
            model_type=model_type, hidden_size=32, num_hidden_layers=2,
            intermediate_size=64, num_attention_heads=4, rms_norm_eps=1e-5,
            vocab_size=32, num_key_value_heads=4,
        )
        return qwen2.Model(args)
    if model_type == "qwen3":
        args = qwen3.ModelArgs(
            model_type=model_type, hidden_size=32, num_hidden_layers=2,
            intermediate_size=64, num_attention_heads=4, rms_norm_eps=1e-5,
            vocab_size=32, num_key_value_heads=4, max_position_embeddings=128,
            head_dim=8, tie_word_embeddings=True, rope_theta=10000,
        )
        return qwen3.Model(args)
    args = gpt2.ModelArgs(
        model_type=model_type, n_ctx=128, n_embd=32, n_head=4, n_layer=2,
        n_positions=128, layer_norm_epsilon=1e-5, vocab_size=32,
    )
    return gpt2.Model(args)


@pytest.mark.parametrize("model_type", ["llama", "qwen2", "qwen3", "gpt2"])
def test_zero_step_matches_ordinary_model(model_type):
    model = make_model(model_type)
    tokens = mx.array([[3, 4, 5]], dtype=mx.int32)
    expected = model(tokens)
    actual, cache, trace = latent_forward(model, tokens, 0)
    mx.eval(expected, actual)
    np.testing.assert_allclose(np.array(actual), np.array(expected[:, -1:, :]), atol=1e-5)
    assert cache[0].offset == 3
    assert trace == ()


@pytest.mark.parametrize("model_type", ["llama", "qwen2", "qwen3", "gpt2"])
def test_latent_steps_and_markers_advance_cache(model_type):
    model = make_model(model_type)
    tokens = mx.array([[3, 4, 5]], dtype=mx.int32)
    logits, cache, trace = latent_forward(model, tokens, 2, start_id=6, end_id=7)
    assert logits.shape == (1, 1, 32)
    assert len(trace) == 2
    assert all(hidden.shape == (1, 1, 32) for hidden in trace)
    assert cache[0].offset == 7

    generated, next_cache, _ = generate_tokens(model, tokens, 2, 2, 6, 7)
    assert generated.shape == (1, 2)
    assert next_cache[0].offset == 8
    assert int(generated[0, 0]) == int(mx.argmax(logits[0, -1]))


@pytest.mark.parametrize("model_type", ["llama", "qwen2", "qwen3"])
def test_single_latent_step_matches_manual_embedding_injection(model_type):
    model = make_model(model_type)
    tokens = mx.array([[3, 4, 5]], dtype=mx.int32)
    cache = make_prompt_cache(model)
    hidden = model.model(tokens, cache=cache)
    hidden = model.model(mx.zeros((1, 1), dtype=mx.int32), cache=cache,
                         input_embeddings=hidden[:, -1:, :])
    expected = (model.model.embed_tokens.as_linear(hidden) if model.args.tie_word_embeddings
                else model.lm_head(hidden))
    actual, _, trace = latent_forward(model, tokens, 1)
    mx.eval(expected, actual)
    np.testing.assert_allclose(np.array(actual), np.array(expected), atol=1e-5)
    np.testing.assert_allclose(np.array(trace[0]), np.array(hidden), atol=1e-5)


def test_invalid_marker_is_rejected():
    model = make_model("llama")
    with pytest.raises(ValueError, match="start_id"):
        latent_forward(model, mx.array([[3]]), 1, start_id=32)


def test_zero_steps_ignore_markers():
    model = make_model("llama")
    tokens = mx.array([[3, 4, 5]], dtype=mx.int32)
    ordinary, plain_cache, _ = latent_forward(model, tokens, 0)
    marked, marker_cache, _ = latent_forward(model, tokens, 0, 6, 7)
    np.testing.assert_allclose(np.array(ordinary), np.array(marked), atol=1e-5)
    assert plain_cache[0].offset == marker_cache[0].offset == 3


def test_eos_stops_before_extra_cache_update():
    model = make_model("llama")
    tokens = mx.array([[3, 4, 5]], dtype=mx.int32)
    logits, _, _ = latent_forward(model, tokens, 0)
    eos_id = int(mx.argmax(logits[0, -1]))
    generated, cache, _ = generate_tokens(model, tokens, 0, 5, eos_token_ids=(eos_id,))
    assert generated.shape == (1, 1)
    assert int(generated[0, 0]) == eos_id
    assert cache[0].offset == 3


def test_gpt2_latent_step_adds_position_embedding():
    model = make_model("gpt2")
    tokens = mx.array([[3, 4, 5]], dtype=mx.int32)
    cache = make_prompt_cache(model)
    first = model.model(tokens, cache=cache)[:, -1:, :]
    body = model.model
    hidden = first + body.wpe(mx.array([[3]], dtype=mx.int32))
    mask = create_attention_mask(hidden, cache[0])
    for layer, layer_cache in zip(body.h, cache):
        hidden = layer(hidden, mask, cache=layer_cache)
    expected = body.wte.as_linear(body.ln_f(hidden))
    actual, _, trace = latent_forward(model, tokens, 1)
    mx.eval(expected, actual)
    np.testing.assert_allclose(np.array(actual), np.array(expected), atol=1e-5)
    assert len(trace) == 1


@pytest.mark.parametrize("model_type", ["llama", "qwen2", "qwen3", "gpt2"])
@pytest.mark.parametrize("mode,passes,steps", [("off",1,0),("loop",2,0),("coconut",1,2),("both",2,2)])
def test_recurrent_chunking_and_cache_isolation(model_type, mode, passes, steps):
    from littlebit_runtime.modes import InferencePlan
    from littlebit_runtime.mlx_latent import recurrent_forward, _hidden, _logits
    model = make_model(model_type)
    plan = InferencePlan(mode, passes, steps)
    ids = mx.array([[3, 4, 5, 1]], dtype=mx.int32)
    logits, cache = recurrent_forward(model, ids, plan, batch_size=2)
    initial = np.array(logits)
    assert len({id(c[0]) for c in cache}) == passes
    embed = model.model.wte if model_type == "gpt2" else model.model.embed_tokens
    # Independent replay from position zero, without any persisted KV state.
    sequence = embed(ids)
    for i in range(steps+2):
        hidden = sequence
        for _ in range(passes):
            hidden = _hidden(model, mx.zeros(hidden.shape[:2], dtype=ids.dtype), None, hidden)
        if i >= steps:
            np.testing.assert_allclose(np.array(logits), np.array(_logits(model, hidden[:, -1:])), atol=2e-5)
            assert [c[0].offset for c in cache] == [4+i]*passes
        if i < steps:
            sequence = mx.concatenate([sequence, hidden[:, -1:]], axis=1)
        elif i == steps:
            more = mx.array([[7]], dtype=mx.int32)
            sequence = mx.concatenate([sequence, embed(more)], axis=1)
            logits, cache = recurrent_forward(model, more, plan, state=cache)
    new, _ = recurrent_forward(model, ids, plan)
    np.testing.assert_allclose(initial, np.array(new), atol=2e-5)
