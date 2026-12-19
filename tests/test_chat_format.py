"""Template contracts for the model builder and chat history."""

import json
from dataclasses import replace

import gguf
import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from littlebit_runtime import chat_format, modes, packing
from littlebit_runtime.parameters import SettingsStore
from littlebit_runtime.web import Model


def test_variant_honors_only_declared_template_features(tmp_path):
    template = """{% for turn in messages %}{{ turn.role }}={{ turn.content }};{% endfor %}
{{ 'loop' ~ loop_passes if enable_loop else '' }}{{ 'slot' ~ latent_steps if enable_coconut else '' }}
{{ 'packed' if enable_littlebit else '' }}{{ 'think' if enable_thinking else '' }}{{ reasoning_effort }}
{% if add_generation_prompt %}assistant={% endif %}"""
    path = tmp_path / "chat_template.jinja"
    path.write_text(template)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")), chat_template=template
    )
    model = Model("mlx/example", "example", "mlx", tmp_path, architecture="llama")
    supplied = {"reasoning_effort": "high", "enable_thinking": True}
    messages = [{"role": "system", "content": "Style"}, {"role": "user", "content": "Question"}]
    for mode in ("off", "loop", "coconut", "both"):
        for packed in (True, False):
            item = replace(model, variant_mode=mode, littlebit=packed)
            plan = modes.validate_load(item, {}, False)
            options = chat_format.template_options(item, plan, {}, supplied)
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **options
            )
            assert "system=Style;user=Question;" in prompt and prompt.endswith("assistant=")
            assert ("loop2" in prompt) == (mode in ("loop", "both"))
            assert ("slot1" in prompt) == (mode in ("coconut", "both"))
            assert ("packed" in prompt) == packed
            assert "thinkhigh" in prompt
    assert path.read_text() == template
    assert supplied == {"reasoning_effort": "high", "enable_thinking": True}
    path.write_text("{# enable_loop enable_thinking #}{{ 'enable_coconut' }}{{ messages[0].content }}")
    assert chat_format.template_options(item, plan, {}, supplied) == supplied
    assert not chat_format.display_profile(item)["can_toggle_thinking"]
    with pytest.raises(ValueError):
        chat_format.template_options(item, plan, {}, {"chat_template": "replace"})


def test_gguf_pack_preserves_template_and_history(tmp_path):
    template = "{{ '<|im_start|>assistant' }}{% if enable_coconut %}slot{% endif %}"
    path = tmp_path / "model.gguf"
    writer = gguf.GGUFWriter(path, "llama")
    writer.add_chat_template(template)
    writer.add_tensor("blk.0.ffn_up.weight", np.ones((16, 16), np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    packed = tmp_path / "packed.gguf"
    packing.initialize_gguf(path, packed, lambda *_: None)
    model = Model("gguf/packed.gguf", "packed", "cpu", packed, architecture="llama", littlebit=True)
    assert chat_format.model_template(model) == template
    assert chat_format.display_profile(model) == {
        "protocols": ["chatml"],
        "thinking": [],
        "can_toggle_thinking": False,
    }
    plan = modes.InferencePlan("both", 2, 1)
    assert chat_format.template_options(model, plan, {}) == {"enable_coconut": True}
    turns = [{"role": "assistant", "content": "result", "reasoning_content": "previous"}]
    assert chat_format.template_messages(model, turns) == turns


def test_special_reasoning_tokens_and_prefill():
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "first": 1, "second": 2}, unk_token="[UNK]")),
        chat_template="{{ '<think>' }}",
        additional_special_tokens=["<think>", "</think>"],
    )
    tokenizer.add_special_tokens({"additional_special_tokens": ["<think>", "</think>"]})
    start, end = (tokenizer.convert_tokens_to_ids(s) for s in ("<think>", "</think>"))
    for prompt, tokens in (([start], [1, end, 2]), ([start, end], [start, 1, end, 2]), ([start, end], [2])):
        decoder = chat_format.ReplyDecoder(tokenizer, prompt)
        for ident in tokens:
            text = decoder.decode(ident)
        channels = [chunk["choices"][0]["delta"] for chunk in decoder.deltas(text, 0)]
        expected = [{"reasoning_content": "first"}] if 1 in tokens else []
        assert channels == expected + [{"content": "second"}]


def test_code_and_multi_token_prefill():
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({"[UNK]": 0, "`": 1, "example": 2, "<think>": 3}, unk_token="[UNK]")
        ),
        chat_template="{{ '<think>' }}",
    )
    decoder = chat_format.ReplyDecoder(tokenizer, [3])
    chunk = next(decoder.deltas(decoder.decode(2), 0))
    assert chunk["thinking_prefix"] == "<think>"
    tokenizer.add_special_tokens({"additional_special_tokens": ["<think>", "</think>"]})
    start, end = tokenizer.convert_tokens_to_ids(["<think>", "</think>"])
    decoder = chat_format.ReplyDecoder(tokenizer, [2])
    for ident in (1, start, 2, end, 1):
        text = decoder.decode(ident)
    assert text == "`<think>example</think>`"
    assert next(decoder.deltas(text, 0))["choices"][0]["delta"] == {"content": text}


def test_retired_settings_and_presets_preserve_other_values(tmp_path):
    settings = {
        "inference_mode": "loop",
        "loop_passes": 4,
        "latent_steps": 2,
        "temperature": 0.2,
        "system_prompt": "Keep this",
        "enable_thinking": False,
    }
    (tmp_path / SettingsStore.FILENAME).write_text(
        json.dumps(
            {
                "chat_models": {"a": settings},
                "server_models": {"a": settings},
                "presets": {"p": {"params": dict(settings, optimization="memory")}},
            }
        )
    )
    store = SettingsStore(tmp_path)
    expected = {"temperature": 0.2, "system_prompt": "Keep this", "enable_thinking": False}
    for scope in ("chat", "server"):
        assert store.get_model_params(scope, "a") == expected
        store.set_model_params(scope, "a", {"optimization": "repeat"})
        assert store.apply_preset("p", scope, "a") == dict(expected, optimization="repeat")
