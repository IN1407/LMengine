"""HGRN2 FLA checkpoint mapping and quadratic attention parity."""

import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from littlebit_runtime.checkpoint import Checkpoint
from littlebit_runtime.hgrn2_backend import (
    HGRN2Config, HGRN2ForCausalLM, forward_tokens, load_model,
)
from littlebit_runtime.research_models import PackedLinear


def config_dict(*, short_conv=True, lower_bound=True):
    return dict(
        model_type="hgrn2", vocab_size=32, hidden_size=16, num_hidden_layers=3,
        num_heads=2, expand_ratio=8, intermediate_size=32,
        use_short_conv=short_conv, conv_size=3, use_lower_bound=lower_bound,
        norm_eps=1e-6, elementwise_affine=True, tie_word_embeddings=False,
        hidden_act="swish",
    )


def independent_attention(attn, x, lower_bound):
    """Quadratic sum over all prior keys, without using the recurrent update."""
    batch, length, _ = x.shape
    q, f, v = attn.q_proj(x), attn.f_proj(x), attn.i_proj(x)
    if attn.use_short_conv:
        for label in ("q", "f", "v"):
            values = locals()[label]
            layer = getattr(attn, {"q": "q_conv1d", "f": "f_conv1d", "v": "i_conv1d"}[label])
            padded = F.pad(values.transpose(1, 2), (layer.kernel_size[0] - 1, 0))
            result = F.conv1d(padded, layer.weight, layer.bias, groups=layer.groups).transpose(1, 2)
            if label == "q":
                q = result
            elif label == "f":
                f = result
            else:
                v = result
    q = F.silu(q).reshape(batch, length, attn.num_heads, attn.key_dim)
    forget = torch.sigmoid(f)
    if lower_bound is not None:
        forget = lower_bound + (1 - lower_bound) * forget
    forget = forget.reshape_as(q)
    key = 1 - forget
    value = v.reshape(batch, length, attn.num_heads, attn.value_dim)
    outputs = []
    for t in range(length):
        result = torch.zeros_like(value[:, 0])
        for s in range(t + 1):
            decay = forget[:, s + 1:t + 1].prod(dim=1) if s < t else torch.ones_like(key[:, s])
            score = (q[:, t] * key[:, s] * decay).sum(-1) * attn.key_dim**-0.5
            result = result + score.unsqueeze(-1) * value[:, s]
        outputs.append(attn.o_proj(attn.g_norm(result.reshape(batch, -1))))
    return torch.stack(outputs, dim=1)


def independent_model(model, input_ids):
    hidden = model.model.embeddings(input_ids)
    bounds = None
    if model.config.use_lower_bound:
        bounds = model.model.lower_bounds.softmax(0, dtype=torch.float32)
        bounds = bounds.cumsum(0) - bounds[0]
    for index, block in enumerate(model.model.layers):
        bound = bounds[index] if index > 0 and bounds is not None else None
        hidden = hidden + independent_attention(block.attn, block.attn_norm(hidden), bound)
        hidden = hidden + block.mlp(block.mlp_norm(hidden))
    return model.lm_head(model.model.norm(hidden))


@pytest.mark.parametrize("short_conv", [False, True])
@pytest.mark.parametrize("lower_bound", [False, True])
def test_quadratic_reference_matches_recurrent_and_chunked(short_conv, lower_bound):
    torch.manual_seed(101)
    model = HGRN2ForCausalLM(HGRN2Config.from_dict(config_dict(
        short_conv=short_conv, lower_bound=lower_bound,
    ))).eval()
    tokens = torch.tensor([[3, 4, 5, 6, 7]])
    with torch.inference_mode():
        expected = independent_model(model, tokens)
        whole, state = forward_tokens(model, tokens)
        first, first_state = forward_tokens(model, tokens[:, :2])
        rest, end_state = forward_tokens(model, tokens[:, 2:], state=first_state)
        separate = torch.cat((first, rest), dim=1)
    torch.testing.assert_close(whole, expected, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(separate, whole, atol=3e-5, rtol=3e-5)
    assert end_state.tokens_seen == state.tokens_seen == 5
    assert len(state.layers) == 3
    assert (state.layers[0].convolution is not None) == short_conv


def test_dense_checkpoint_mapping_is_strict(tmp_path):
    torch.manual_seed(102)
    raw = config_dict()
    model = HGRN2ForCausalLM(HGRN2Config.from_dict(raw)).eval()
    (tmp_path / "config.json").write_text(json.dumps(raw))
    weights = {name: tensor.detach().contiguous().clone()
               for name, tensor in model.state_dict().items()}
    save_file(weights, tmp_path / "model.safetensors")
    loaded, config = load_model(tmp_path)
    assert config.model_type == "hgrn2"
    tokens = torch.tensor([[3, 4, 5]])
    actual, _ = forward_tokens(loaded, tokens)
    expected, _ = forward_tokens(model, tokens)
    torch.testing.assert_close(actual, expected)

    del weights["model.layers.0.attn.q_proj.weight"]
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing"):
        load_model(tmp_path)


def test_littlebit_projection_uses_fla_name(tmp_path):
    torch.manual_seed(103)
    raw = config_dict(short_conv=False)
    model = HGRN2ForCausalLM(HGRN2Config.from_dict(raw)).eval()
    prefix = "model.layers.0.attn.q_proj"
    width = raw["hidden_size"]
    rank = 4
    u = torch.randint(0, 2, (width, rank)).float() * 2 - 1
    v = torch.randint(0, 2, (rank, width)).float() * 2 - 1
    weights = {name: tensor.detach().contiguous().clone()
               for name, tensor in model.state_dict().items() if name != prefix + ".weight"}
    weights[prefix + ".U"] = u
    weights[prefix + ".V"] = v
    for name, length in (("u1", width), ("u2", rank), ("v1", rank), ("v2", width)):
        weights[prefix + "." + name] = torch.rand(length) + 0.1
    (tmp_path / "config.json").write_text(json.dumps(raw))
    save_file(weights, tmp_path / "model.safetensors")
    layer = dict(model.named_modules())[prefix]
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(Checkpoint(tmp_path).dense_weight(prefix).copy()))
    loaded, _ = load_model(tmp_path)
    assert isinstance(dict(loaded.named_modules())[prefix], PackedLinear)
    actual, _ = forward_tokens(loaded, torch.tensor([[3, 4, 5]]))
    expected, _ = forward_tokens(model, torch.tensor([[3, 4, 5]]))
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)


def test_hybrid_attnres_is_rejected():
    with pytest.raises(ValueError, match="different graph"):
        HGRN2Config.from_dict({**config_dict(), "attnres_block_size": 2})
