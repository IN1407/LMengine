"""Numeric contracts for depth recurrence and continuous latent positions."""

import unittest

import torch
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    GPT2Config,
    GPT2LMHeadModel,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from littlebit_runtime import reference, transformers_backend
from littlebit_runtime.modes import InferencePlan, RecurrentTransformer


def fixtures():
    kwargs = dict(
        vocab_size=37,
        hidden_size=32,
        head_dim=8,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    for cls, cfg in [
        (LlamaForCausalLM, LlamaConfig),
        (Qwen2ForCausalLM, Qwen2Config),
        (Qwen3ForCausalLM, Qwen3Config),
    ]:
        torch.manual_seed(725)
        yield cls(cfg(**kwargs)).eval()
    torch.manual_seed(726)
    yield GPT2LMHeadModel(
        GPT2Config(
            vocab_size=37, n_embd=32, n_layer=2, n_head=4, n_positions=64, bos_token_id=1, eos_token_id=2
        )
    ).eval()


def replay(model, ids, passes, steps, generated=()):
    """Recompute the whole sequence at each position, without using a KV cache."""
    x = model.get_input_embeddings()(ids)
    for pos in range(steps + len(generated) + 1):
        h = x
        for _ in range(passes):
            h = model.base_model(inputs_embeds=h, use_cache=False, return_dict=True).last_hidden_state
        if pos == steps + len(generated):
            return model.get_output_embeddings()(h[:, -1:])
        extra = (
            h[:, -1:]
            if pos < steps
            else model.get_input_embeddings()(torch.tensor([[generated[pos - steps]]]))
        )
        x = torch.cat([x, extra], dim=1)


class ModeTests(unittest.TestCase):
    @torch.inference_mode()
    def test_cached_logits_match_independent_replay(self):
        ids = torch.tensor([[2, 7, 11, 13]])
        for model in fixtures():
            for mode, passes, steps in (("off", 1, 0), ("loop", 2, 0), ("coconut", 1, 2), ("both", 2, 2)):
                with self.subTest(arch=model.config.model_type, mode=mode):
                    plan = InferencePlan.parse(dict(inference_mode=mode, loop_passes=2, latent_steps=2))
                    self.assertEqual((plan.passes, plan.latent_steps), (passes, steps))
                    backend = RecurrentTransformer(plan)
                    logits, cache = backend.forward_tokens(model, ids)
                    initial = logits[:, -1:].clone()
                    for generated in ([], [8], [8, 5]):
                        if generated:
                            logits, cache = backend.forward_tokens(
                                model, torch.tensor([generated[-1:]]), state=cache
                            )
                        expected = replay(model, ids, passes, steps, generated)
                        torch.testing.assert_close(logits[:, -1:], expected, rtol=1e-4, atol=2e-5)
                        self.assertEqual(len({id(c) for c in cache}), passes)
                        self.assertEqual(
                            [c.get_seq_length() for c in cache], [4 + steps + len(generated)] * passes
                        )
                    again, _ = backend.forward_tokens(model, ids)
                    torch.testing.assert_close(initial, again[:, -1:])

    def test_mode_contract(self):
        for invalid in (
            {"inference_mode": "bogus"},
            {"inference_mode": False},
            {"inference_mode": None},
            {"loop_passes": True},
            {"loop_passes": 1},
            {"latent_steps": False},
            {"latent_steps": 0},
            {"latent_steps": 17},
            {"loop_passes": 9},
        ):
            with self.assertRaises(ValueError, msg=invalid):
                InferencePlan.parse(invalid)

    def test_context_and_actual_mode_trace(self):
        class Tok:
            eos_token_id = None
            bos_token_id = 1

            def encode(self, *a, **kw):
                return [2, 3, 4, 5]

            def decode(self, ids, **kw):
                return "x" * len(ids)

        plan = InferencePlan.parse({"inference_mode": "both", "latent_steps": 2})
        engine = reference.ReferenceEngine(
            next(fixtures()), transformers_backend, Tok(), "test", ctx=8, plan=plan
        )
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3}
        with self.assertRaisesRegex(ValueError, "context"):
            list(engine.reply(body))
        event = list(engine.reply({**body, "max_tokens": -1, "include_raw": True}))[-1]
        self.assertEqual(event["usage"]["completion_tokens"], 2)
        self.assertEqual(event["usage"]["prompt_tokens"], 4)
        self.assertEqual(event["inference"]["mode"], "both")
        self.assertEqual(event["inference"]["latent_steps"], 2)
        self.assertEqual(event["inference"]["passes"], 2)
        self.assertIn("latent", event["raw"]["note"].lower())


@torch.inference_mode()
def test_additional_decoder_replay():
    from transformers import AutoConfig, AutoModelForCausalLM
    from littlebit_runtime.modes import HF_ARCHES, ARCHITECTURES
    ids = torch.tensor([[2, 3, 7]])
    plan = InferencePlan.parse({"inference_mode": "both"})
    for arch in sorted(HF_ARCHES - ARCHITECTURES):
        options = dict(vocab_size=41, hidden_size=32, intermediate_size=64,
                       num_hidden_layers=2, num_attention_heads=4,
                       num_key_value_heads=2, max_position_embeddings=128,
                       pad_token_id=0, eos_token_id=1, bos_token_id=2)
        if arch == "opt":
            options.update(ffn_dim=64, word_embed_proj_dim=16)
        if arch in ("mixtral", "qwen2_moe", "qwen3_moe"):
            options.update(num_local_experts=4, num_experts=4, num_experts_per_tok=2,
                           moe_intermediate_size=32, shared_expert_intermediate_size=32)
        torch.manual_seed(412)
        model = AutoModelForCausalLM.from_config(AutoConfig.for_model(arch, **options)).eval()
        backend = RecurrentTransformer(plan)
        logits, caches = backend.forward_tokens(model, ids)
        torch.testing.assert_close(logits, replay(model, ids, 2, 1), rtol=1e-4, atol=2e-5)
        next_logits, caches = backend.forward_tokens(model, torch.tensor([[9]]), state=caches)
        torch.testing.assert_close(next_logits, replay(model, ids, 2, 1, [9]), rtol=1e-4, atol=2e-5)
        assert [cache.get_seq_length() for cache in caches] == [5, 5]
