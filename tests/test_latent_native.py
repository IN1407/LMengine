"""Compare continuous hidden-state feedback in GGML against Transformers."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIB = Path(os.environ.get("LITTLEBIT_TEST_BUILD", ROOT / "build/metal")).resolve() / "bin"


@unittest.skipUnless((LIB / "llama-latent").is_file(), "build llama-latent first")
class LatentNativeTest(unittest.TestCase):
    def test_feedback_matches_transformers(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM, GPT2Config, GPT2LMHeadModel, Qwen3Config, Qwen3ForCausalLM

        sys.path.insert(0, str(ROOT / "llama.cpp"))
        from conversion import get_model_class

        configs = [
            (LlamaForCausalLM, LlamaConfig(vocab_size=32, hidden_size=64, intermediate_size=96,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)),
            (Qwen3ForCausalLM, Qwen3Config(vocab_size=32, hidden_size=64, head_dim=16, intermediate_size=96,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)),
            (GPT2LMHeadModel, GPT2Config(vocab_size=32, n_embd=64, n_head=4, n_layer=2,
                n_positions=64, n_ctx=64, bos_token_id=0, eos_token_id=1)),
        ]
        for factory, config in configs:
            with self.subTest(architecture=config.model_type), tempfile.TemporaryDirectory() as temp:
                path = Path(temp)
                torch.manual_seed(56)
                model = factory(config).eval()
                model.save_pretrained(path)
                converter = get_model_class(factory.__name__)
                def vocab(writer):
                    writer.gguf_writer.add_tokenizer_model("none")
                    writer.gguf_writer.add_vocab_size(32)
                gguf = path / "test.gguf"
                import gguf as gguf_module
                with patch.object(converter, "set_vocab", vocab):
                    writer = converter(path, gguf_module.LlamaFileType.ALL_F32, gguf, eager=True)
                    try:
                        writer.write()
                    finally:
                        writer.gguf_writer.close()
                for steps in (0, 3):
                    with self.subTest(steps=steps), torch.inference_mode():
                        prompt = [2, 13, 11] + ([23] if steps else [])
                        output = model(torch.tensor([prompt]), use_cache=True, output_hidden_states=True)
                        expected = [torch.cat((output.hidden_states[-1][0, -1], output.logits[0, -1])).numpy()]
                        for _ in range(steps):
                            output = model(inputs_embeds=output.hidden_states[-1][:, -1:, :],
                                past_key_values=output.past_key_values, use_cache=True, output_hidden_states=True)
                            expected.append(torch.cat((output.hidden_states[-1][0, -1], output.logits[0, -1])).numpy())
                        if steps:
                            output = model(torch.tensor([[24]]), past_key_values=output.past_key_values,
                                use_cache=True, output_hidden_states=True)
                            expected.append(torch.cat((output.hidden_states[-1][0, -1], output.logits[0, -1])).numpy())
                        trace = path / "trace.bin"
                        result = subprocess.run([str(LIB / "llama-latent"), "--model", str(gguf),
                            "--token-ids", "2,13,11", "--latent-steps", str(steps),
                            "--start-token-id", "23", "--end-token-id", "24", "--n-predict", "0",
                            "--gpu-layers", os.environ.get("LITTLEBIT_TEST_GPU_LAYERS", "0"), "--trace", str(trace)],
                            capture_output=True)
                        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
                        actual = np.fromfile(trace, np.float32).reshape(-1, 96)
                        np.testing.assert_allclose(actual, expected, atol=4e-4, rtol=2e-3)

    def test_requires_trained_markers(self):
        result = subprocess.run([str(LIB / "llama-latent"), "--model", "missing.gguf"], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"trained marker token IDs", result.stderr)
