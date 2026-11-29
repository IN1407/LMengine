"""Portable Megalodon equations against the pinned author's reference formulas."""

import json
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from littlebit_runtime.megalodon_backend import (
    ComplexEMA, MovingAverageGatedAttention, TimestepNorm, Model,
    forward_tokens, load_model,
)


def tiny_config():
    return dict(
        model_type="megalodon", vocab_size=32, num_layers=2, model_dim=8,
        z_dim=8, value_dim=8, num_heads=2, ffn_hidden_dim=16,
        cema_ndim=4, chunk_size=4, norm_num_groups=2,
        norm_affine=True, norm_eps=1e-5, rope_base=10000.0,
        output_size=-1, swiglu=True, rescale_nffn=True, scale_emb=True,
        share_emb=False,
    )


def test_complex_ema_matches_author_convolution_and_nonzero_initial_state():
    torch.manual_seed(41)
    ema = ComplexEMA(3, 4).eval()
    values = torch.randn(2, 6, 3)
    initial = torch.complex(torch.randn(2, 3, 4), torch.randn(2, 3, 4))
    p, q, gamma = ema.coefficients()
    kernel = torch.stack([(p * gamma * q.pow(lag)).real.sum(-1)
                          for lag in range(values.shape[1])], dim=-1)
    expected = []
    for t in range(values.shape[1]):
        convolution = sum(values[:, t - lag] * kernel[:, lag] for lag in range(t + 1))
        bias = (initial * gamma * q.pow(t + 1)).real.sum(-1)
        expected.append(convolution + bias + values[:, t] * ema.omega[:, 0])
    expected = torch.stack(expected, dim=1)

    state = initial.clone()
    actual = []
    for t in range(values.shape[1]):
        output, state = ema.step(values[:, t], state)
        actual.append(output)
    torch.testing.assert_close(torch.stack(actual, dim=1), expected, atol=2e-6, rtol=2e-6)
    closed_state = initial * q.pow(values.shape[1])
    for t in range(values.shape[1]):
        closed_state += values[:, t, :, None] * p * q.pow(values.shape[1] - 1 - t)
    torch.testing.assert_close(state, closed_state, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("prior_count", [0, 2])
def test_timestep_norm_matches_cumulative_group_population_moments(prior_count):
    torch.manual_seed(42)
    norm = TimestepNorm(6, 2, prior_count=prior_count)
    with torch.no_grad():
        norm.prior_mean.copy_(torch.tensor([0.5, -0.75]))
        norm.prior_logv.copy_(torch.tensor([1.5, 0.5]).log())
        norm.weight.copy_(torch.randn(6) * 0.2)
        norm.bias.copy_(torch.randn(6) * 0.1)
    values = torch.randn(2, 5, 6)
    state = None
    for t in range(values.shape[1]):
        actual, state = norm.step(values[:, t], state)
        grouped = values[:, :t + 1].reshape(2, t + 1, 2, 3)
        local_mean = grouped.mean(-1)
        local_second = grouped.square().mean(-1)
        base_count = prior_count
        sum_mean = prior_count * norm.prior_mean + local_mean.sum(1)
        sum_second = prior_count * (norm.prior_logv.exp() + norm.prior_mean.square()) + local_second.sum(1)
        expected_mean = sum_mean / (base_count + t + 1)
        expected_var = sum_second / (base_count + t + 1) - expected_mean.square()
        expected = ((grouped[:, -1] - expected_mean[..., None]) /
                    torch.sqrt(expected_var[..., None] + norm.eps)).reshape(2, 6)
        expected = expected * (norm.weight + 1) + norm.bias
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        assert torch.all(state[0] == prior_count + t + 1)
        torch.testing.assert_close(state[1], expected_mean, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(state[2], expected_var, atol=2e-6, rtol=2e-6)


def _rotate_pairs(values, freqs, position):
    paired = values.reshape(*values.shape[:-1], -1, 2)
    angle = position * freqs
    cosine, sine = angle.cos(), angle.sin()
    real = paired[..., 0] * cosine - paired[..., 1] * sine
    imag = paired[..., 0] * sine + paired[..., 1] * cosine
    return torch.stack((real, imag), dim=-1).flatten(-2)


def test_attention_rotation_and_cache_reset_at_chunk_boundary():
    torch.manual_seed(43)
    config = SimpleNamespace(**tiny_config())
    attention = MovingAverageGatedAttention(config).eval()
    values = torch.randn(1, 10, 8)
    freqs = torch.tensor([1.0, 0.1])
    state = None
    manual_norm = manual_ema = None
    keys = []
    vals = []
    for t in range(values.shape[1]):
        x = values[:, t]
        normalized, manual_norm = attention.timenorm.step(x, manual_norm)
        moving, manual_ema = attention.cema.step(normalized, manual_ema)
        mx = attention.rmsnorm(moving)
        z = attention.znorm(attention.wz(mx).reshape(1, 2, 4)).flatten(1)
        q, k = (z[:, None, :] * ((attention.gamma + 1) / 2) + attention.beta).unbind(1)
        position = t % config.chunk_size
        q = _rotate_pairs(q.reshape(1, 2, 4), freqs, position)
        k = _rotate_pairs(k.reshape(1, 2, 4), freqs, position)
        value = F.silu(attention.wv(normalized)).reshape(1, 2, 4)
        keys.append(k)
        vals.append(value)
        scores = torch.einsum("bhd,bthd->bht", q, torch.stack(keys, 1))
        probs = scores.softmax(-1)
        context = torch.einsum("bht,bthd->bhd", probs, torch.stack(vals, 1)).flatten(1)
        expected = attention.wh1(mx) + attention.wh2(context * F.silu(attention.wr(mx))) + x
        actual, state = attention.step(x, freqs, state)
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
        assert state[0] == (t + 1) % config.chunk_size
        if (t + 1) % config.chunk_size == 0:
            assert state[1] is state[2] is None
            keys.clear()
            vals.clear()


def test_strict_tiny_checkpoint_roundtrip_and_stream_reset(tmp_path):
    torch.manual_seed(44)
    config = tiny_config()
    model = Model(config).eval()
    (tmp_path / "config.json").write_text(json.dumps(config))
    weights = {name: value.detach().contiguous().clone()
               for name, value in model.state_dict().items()}
    save_file(weights, tmp_path / "model.safetensors")
    loaded, _ = load_model(tmp_path)
    tokens = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]])
    reference, _ = forward_tokens(model, tokens)
    whole, whole_state = forward_tokens(loaded, tokens)
    first, state = forward_tokens(loaded, tokens[:, :3])
    middle, state = forward_tokens(loaded, tokens[:, 3:8], state)
    last, state = forward_tokens(loaded, tokens[:, 8:], state)
    torch.testing.assert_close(whole, reference, atol=4e-5, rtol=4e-5)
    torch.testing.assert_close(torch.cat((first, middle, last), dim=1), whole,
                               atol=4e-5, rtol=4e-5)
    fresh, _ = forward_tokens(loaded, tokens[:, :3])
    torch.testing.assert_close(fresh, first)
    assert state[0][0][0] == whole_state[0][0][0] == 3

    del weights["layers.0.mega.cema.alpha"]
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(RuntimeError, match="Missing key"):
        load_model(tmp_path)
