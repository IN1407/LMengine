"""Small seeded parity tests for the PyTorch research model backend."""

import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import CONFIG_MAPPING, MODEL_FOR_CAUSAL_LM_MAPPING

from littlebit_runtime.checkpoint import Checkpoint
from littlebit_runtime.research_models import (
    PackedLinear, forward_tokens, generate_tokens, load_model,
)


CONFIGS = {
    "recurrent_gemma": dict(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=4, lru_width=32,
        attention_window_size=4, block_types=["recurrent", "attention", "recurrent"],
    ),
    "zamba2": dict(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        layers_block_type=["linear_attention", "hybrid"], mamba_d_state=4,
        mamba_d_conv=2, mamba_expand=2, n_mamba_heads=4, mamba_ngroups=1,
        num_attention_heads=4, num_key_value_heads=4, adapter_rank=4, num_mem_blocks=1,
    ),
    "xlstm": dict(
        vocab_size=32, hidden_size=128, num_hidden_layers=1, num_heads=2,
        ffn_round_up_to_multiple_of=16,
    ),
    "blt": dict(
        vocab_size=260, patch_in_forward=True, patching_mode="static", patch_size=2,
        cross_attn_k=2, encoder_hash_byte_group_size=[],
        encoder_config=dict(vocab_size=260, hidden_size=16, num_attention_heads=4,
                            num_hidden_layers=1, hidden_size_global=32, cross_attn_k=2,
                            intermediate_size=32),
        decoder_config=dict(vocab_size=260, hidden_size=16, num_attention_heads=4,
                            num_hidden_layers=1, hidden_size_global=32, cross_attn_k=2,
                            intermediate_size=32),
        global_config=dict(hidden_size=32, num_attention_heads=4,
                           num_hidden_layers=1, intermediate_size=64),
        patcher_config=dict(vocab_size=260, hidden_size=16, num_attention_heads=4,
                            num_hidden_layers=1, intermediate_size=32),
    ),
}


def make_checkpoint(tmp_path, model_type):
    torch.manual_seed(17)
    config = CONFIG_MAPPING[model_type](**CONFIGS[model_type])
    reference = MODEL_FOR_CAUSAL_LM_MAPPING[type(config)](config).eval()
    name, layer = next((name, layer) for name, layer in reference.named_modules()
                       if isinstance(layer, torch.nn.Linear) and name != "lm_head")
    out_features, in_features = layer.weight.shape
    rank = 4
    u = torch.randint(0, 2, (out_features, rank), dtype=torch.int32).float() * 2 - 1
    v = torch.randint(0, 2, (rank, in_features), dtype=torch.int32).float() * 2 - 1
    scales = {
        "u1": torch.randn(out_features).abs() + 0.01,
        "u2": torch.randn(rank).abs() + 0.01,
        "v1": torch.randn(rank).abs() + 0.01,
        "v2": torch.randn(in_features).abs() + 0.01,
    }
    weights = {key: value.detach().cpu().contiguous().clone()
               for key, value in reference.state_dict().items() if key != name + ".weight"}
    weights[name + ".U"] = u
    weights[name + ".V"] = v
    for key, value in scales.items():
        weights[name + "." + key] = value
    save_file(weights, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps(config.to_dict()))
    reconstructed = torch.from_numpy(Checkpoint(tmp_path).dense_weight(name).copy())
    with torch.no_grad():
        layer.weight.copy_(reconstructed)
    return reference, name


@pytest.mark.parametrize("model_type", CONFIGS)
def test_checkpoint_loading_and_prefill_decode(tmp_path, model_type):
    reference, packed_name = make_checkpoint(tmp_path, model_type)
    loaded, config = load_model(tmp_path)
    assert config.model_type == model_type
    assert isinstance(dict(loaded.named_modules())[packed_name], PackedLinear)
    assert dict(loaded.named_modules())[packed_name].u_0.dtype == torch.int32

    prompt = torch.tensor([[3, 4, 5]], dtype=torch.long)
    next_token = torch.tensor([[6]], dtype=torch.long)
    with torch.inference_mode():
        expected = reference(input_ids=torch.cat((prompt, next_token), dim=1),
                             use_cache=False, logits_to_keep=0).logits
    first, state = forward_tokens(loaded, prompt)
    second, state = forward_tokens(loaded, next_token, state=state)
    assert first.shape == (1, 3, config.vocab_size)
    assert second.shape == (1, 1, config.vocab_size)
    torch.testing.assert_close(second, expected[:, -1:], atol=2e-4, rtol=2e-4)

    generated, final_state = generate_tokens(loaded, prompt, 2)
    assert generated.shape == (1, 2)
    assert final_state.model_type == model_type


def test_unsupported_architecture_is_explicit(tmp_path):
    from littlebit_runtime.research_models import _model_class

    with pytest.raises(ValueError, match="No PyTorch reference backend"):
        _model_class("retnet")


@pytest.mark.parametrize("model_type", CONFIGS)
def test_dense_released_format_loads(tmp_path, model_type):
    torch.manual_seed(23)
    options = dict(CONFIGS[model_type])
    if model_type == "blt":
        options["patching_mode"] = "entropy"
    config = CONFIG_MAPPING[model_type](**options)
    reference = MODEL_FOR_CAUSAL_LM_MAPPING[type(config)](config).eval()
    reference.save_pretrained(tmp_path, safe_serialization=True)
    loaded, _ = load_model(tmp_path)
    tokens = torch.tensor([[3, 4, 5, 6]])
    with torch.inference_mode():
        expected = reference(input_ids=tokens, use_cache=False, logits_to_keep=0).logits
    actual, _ = forward_tokens(loaded, tokens)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_zamba2_rotary_and_shared_attention_adapter(tmp_path, monkeypatch):
    options = dict(CONFIGS["zamba2"], use_mem_rope=True, use_shared_attention_adapter=True, head_dim=16)
    monkeypatch.setitem(CONFIGS, "zamba2", options)
    reference, _ = make_checkpoint(tmp_path, "zamba2")
    loaded, _ = load_model(tmp_path)
    assert not loaded.model.rotary_emb.inv_freq.is_meta
    tokens = torch.tensor([[3, 4, 5, 6, 7, 8]])
    with torch.inference_mode():
        expected = reference(tokens, use_cache=False, logits_to_keep=0).logits
    first, state = forward_tokens(loaded, tokens[:, :3])
    rest, _ = forward_tokens(loaded, tokens[:, 3:], state=state)
    torch.testing.assert_close(torch.cat((first, rest), 1), expected, atol=2e-5, rtol=2e-5)
