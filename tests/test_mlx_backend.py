import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

try:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models import llama
    from mlx_lm.models.cache import make_prompt_cache
except ImportError:
    mx = None


def words(matrix):
    padded = np.pad(matrix < 0, ((0, 0), (0, -matrix.shape[1] % 32)))
    return np.packbits(padded, axis=1, bitorder="little").view("<i4")


@unittest.skipUnless(mx is not None and mx.metal.is_available(), "requires Apple GPU and mlx-lm")
class MLXPackedTests(unittest.TestCase):
    def test_standard_quantized_mlx_checkpoint_with_unindexed_shards(self):
        import mlx.nn as nn
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast
        from littlebit_runtime.mlx_backend import load

        config = dict(model_type="llama", hidden_size=32, num_hidden_layers=1,
                      intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
                      rms_norm_eps=1e-5, vocab_size=32, max_position_embeddings=64,
                      quantization={"bits": 4, "group_size": 32})
        reference = llama.Model(llama.ModelArgs.from_dict(config))
        nn.quantize(reference, bits=4, group_size=32)
        weights = list(tree_flatten(reference.parameters()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(config))
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]")),
                unk_token="[UNK]")
            tokenizer.save_pretrained(path)
            for index, shard in enumerate((weights[::2], weights[1::2]), 1):
                save_file({key: np.array(value) for key, value in shard},
                          path / f"model-{index:05d}-of-00002.safetensors")
            model, loaded_tokenizer, loaded_config = load(path, return_config=True)
            self.assertEqual(loaded_tokenizer.encode("hello"), [1])
            self.assertEqual(loaded_config["quantization"], config["quantization"])
            tokens = mx.array([[1, 3, 4]])
            np.testing.assert_allclose(np.array(model(tokens)), np.array(reference(tokens)), atol=1e-5)

    def test_residual_model_matches_dense_prefill_and_cached_decode(self):
        from littlebit_runtime.mlx_backend import PackedLinear, load_model

        config = dict(
            model_type="llama", hidden_size=40, num_hidden_layers=1,
            intermediate_size=48, num_attention_heads=5, num_key_value_heads=1,
            rms_norm_eps=1e-5, vocab_size=19, attention_bias=True,
            tie_word_embeddings=False, max_position_embeddings=128,
        )
        ref = llama.Model(llama.ModelArgs.from_dict(config))
        state = {key: np.array(value) for key, value in tree_flatten(ref.parameters())}
        prefix = "model.layers.0.self_attn.k_proj."
        shape = state.pop(prefix + "weight").shape
        combined = np.zeros(shape, dtype=np.float32)
        rng = np.random.default_rng(45)
        for rank, suffix in [(37, ""), (13, "_R")]:
            u = rng.choice([-1, 1], (shape[0], rank)).astype(np.float32)
            v = rng.choice([-1, 1], (rank, shape[1])).astype(np.float32)
            u1, u2, v1, v2 = [
                rng.uniform(-0.5, 0.5, d).astype(np.float32)
                for d in (shape[0], rank, rank, shape[1])
            ]
            combined += ((u * u1[:, None] * u2) @ (v * v1[:, None] * v2))
            for label, data in (("U", u), ("V", v)):
                state[prefix + label + suffix + "_packed"] = words(data)
                state[prefix + label + suffix + "_shape"] = np.array(data.shape)
            for label, data in (("u1", u1), ("u2", u2), ("v1", v1), ("v2", v2)):
                state[prefix + label + suffix] = data[None, :]
        ref.layers[0].self_attn.k_proj.weight = mx.array(combined)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(config))
            save_file(state, path / "model.safetensors")
            packed, _ = load_model(path)
        layer = packed.layers[0].self_attn.k_proj
        self.assertIsInstance(layer, PackedLinear)
        self.assertEqual([f.u.dtype for f in layer.factors], [mx.uint32, mx.uint32])
        reference_cache = make_prompt_cache(ref)
        packed_cache = make_prompt_cache(packed)
        for tokens in ([[4, 2, 17]], [[3]], [[8]]):
            tokens = mx.array(tokens)
            np.testing.assert_allclose(
                np.array(packed(tokens, cache=packed_cache)),
                np.array(ref(tokens, cache=reference_cache)),
                rtol=5e-4, atol=5e-5,
            )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch/transformers reference")
    def test_opt_matches_transformers(self):
        import torch
        from transformers import OPTConfig, OPTForCausalLM
        from littlebit_runtime.mlx_opt import Model, ModelArgs

        for pre_norm in (False, True):
            with self.subTest(pre_norm=pre_norm):
                config = OPTConfig(
                    vocab_size=32, hidden_size=16, word_embed_proj_dim=8, ffn_dim=32,
                    num_hidden_layers=2, num_attention_heads=4,
                    do_layer_norm_before=pre_norm, max_position_embeddings=64,
                )
                reference = OPTForCausalLM(config).eval()
                model = Model(ModelArgs.from_dict(config.to_dict()))
                weights = {key: mx.array(val.numpy()) for key, val in reference.state_dict().items()}
                model.load_weights(list(model.sanitize(weights).items()))
                ids = [[2, 13, 11, 5]]
                with torch.inference_mode():
                    expected = reference(torch.tensor(ids)).logits.numpy()
                cache = make_prompt_cache(model)
                np.testing.assert_allclose(
                    np.array(model(mx.array(ids)[:, :-1], cache=cache)), expected[:, :-1], atol=1e-5
                )
                np.testing.assert_allclose(
                    np.array(model(mx.array(ids)[:, -1:], cache=cache)), expected[:, -1:], atol=1e-5
                )


@unittest.skipUnless(mx is not None and mx.metal.is_available(), "requires Apple GPU and mlx-lm")
class MLXOverlayTests(unittest.TestCase):
    def test_gpt2_packed_fused_attention(self):
        from mlx_lm.models import gpt2
        from littlebit_runtime import overlays
        from littlebit_runtime.modes import InferencePlan
        from littlebit_runtime.mlx_backend import PackedLinear
        from littlebit_runtime.mlx_latent import recurrent_forward

        config = dict(model_type="gpt2", n_ctx=64, n_positions=64, n_embd=32,
                      n_layer=1, n_head=4, layer_norm_epsilon=1e-5, vocab_size=32)
        model = gpt2.Model(gpt2.ModelArgs.from_dict(config))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve()
            (path / "config.json").write_text(json.dumps(config))
            save_file({k: np.array(v) for k, v in tree_flatten(model.parameters())},
                      path / "model.safetensors")
            out = path / "stamp.safetensors"
            overlays.convert(path, out, lambda *_: None)
            overlays.install(model, out)
        self.assertIsInstance(model.layers[0].attn.c_attn, PackedLinear)
        logits, cache = recurrent_forward(model, mx.array([[1, 2, 3]]), InferencePlan("both", 2, 1))
        self.assertTrue(mx.isfinite(logits).all().item())
        self.assertEqual([c[0].offset for c in cache], [4, 4])

    def test_sharded_affine_factors_and_combined_inference(self):
        import mlx.nn as nn
        from littlebit_runtime import overlays
        from littlebit_runtime.modes import InferencePlan
        from littlebit_runtime.mlx_backend import PackedLinear
        from littlebit_runtime.mlx_latent import recurrent_forward

        config = dict(model_type="llama", hidden_size=32, num_hidden_layers=1,
                      intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
                      rms_norm_eps=1e-5, vocab_size=32, max_position_embeddings=64,
                      quantization={"bits": 4, "group_size": 32})
        model = llama.Model(llama.ModelArgs.from_dict(config))
        nn.quantize(model, bits=4, group_size=32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve()
            source = path / "model"
            source.mkdir()
            (source / "config.json").write_text(json.dumps(config))
            weights = list(tree_flatten(model.parameters()))
            for i in (0, 1):
                save_file({key: np.array(value) for key, value in weights[i::2]},
                          source / f"model-{i+1:05d}-of-00002.safetensors")
            out = path / "stamp.safetensors"
            self.assertGreater(overlays.estimate(source)[0], 0)
            overlays.convert(source, out, lambda *_: None)
            self.assertEqual(len(overlays.validate(out, "stamp")), 7)
            overlays.install(model, out)
        self.assertIsInstance(model.layers[0].self_attn.q_proj, PackedLinear)
        logits, cache = recurrent_forward(model, mx.array([[1, 2, 3]]), InferencePlan("both", 2, 1))
        self.assertTrue(mx.isfinite(logits).all().item())
        self.assertEqual([c[0].offset for c in cache], [4, 4])


if __name__ == "__main__":
    unittest.main()
