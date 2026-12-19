"""Independent numerical checks for the Rust worker including chunked prefill."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from littlebit_runtime.cli import native_binary

ROOT = Path(__file__).resolve().parents[1]
BACKEND = os.getenv("LMENGINE_TEST_BACKEND", "cpu")
WORKER = native_binary(BACKEND, "lmengine-gguf")


@unittest.skipUnless(WORKER.is_file() and os.getenv("LMENGINE_DISABLE_RUST") != "1", "build-rust first")
class NativeModeTests(unittest.TestCase):
    @torch.inference_mode()
    def test_recurrence_and_latent_feedback(self):
        import gguf

        sys.path.insert(0, str(ROOT / "llama.cpp"))
        from conversion import get_model_class

        kwargs = dict(
            vocab_size=32,
            hidden_size=64,
            head_dim=16,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        for factory, cfg in (
            (LlamaForCausalLM, LlamaConfig(**kwargs)),
            (Qwen2ForCausalLM, Qwen2Config(**kwargs)),
            (Qwen3ForCausalLM, Qwen3Config(**kwargs)),
            (
                GPT2LMHeadModel,
                GPT2Config(
                    vocab_size=32,
                    n_embd=64,
                    n_head=4,
                    n_layer=2,
                    n_positions=64,
                    n_ctx=64,
                    bos_token_id=0,
                    eos_token_id=1,
                ),
            ),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                torch.manual_seed(56)
                model = factory(cfg).eval()
                model.save_pretrained(root)
                converter = get_model_class(factory.__name__)

                def vocab(writer):
                    writer.gguf_writer.add_tokenizer_model("none")
                    writer.gguf_writer.add_vocab_size(32)

                path = root / "test.gguf"
                with patch.object(converter, "set_vocab", vocab):
                    writer = converter(root, gguf.LlamaFileType.ALL_F32, path, eager=True)
                    try:
                        writer.write()
                    finally:
                        writer.gguf_writer.close()
                for mode, passes, steps in [("off", 1, 0), ("loop", 3, 0), ("coconut", 1, 2), ("both", 3, 2)]:
                    with self.subTest(architecture=cfg.model_type, mode=mode):
                        prompt = [2, 13, 11, 4, 8]
                        x = model.get_input_embeddings()(torch.tensor([prompt]))
                        expected = []
                        for i in range(steps + 3):
                            h = x
                            for _ in range(passes):
                                h = model.base_model(
                                    inputs_embeds=h, use_cache=False, return_dict=True
                                ).last_hidden_state
                            if i >= steps:
                                expected.append(model.get_output_embeddings()(h[0, -1]).numpy())
                            if i == steps + 2:
                                break
                            nxt = (
                                h[:, -1:]
                                if i < steps
                                else model.get_input_embeddings()(torch.tensor([[[7, 5][i - steps]]]))
                            )
                            x = torch.cat((x, nxt), dim=1)
                        command = [
                            str(WORKER),
                            "--model",
                            str(path),
                            "--probe",
                            ",".join(map(str, prompt)),
                            "--continuation",
                            "7,5",
                            "--ctx-size",
                            "64",
                            "--batch-size",
                            "2",
                            "--gpu-layers",
                            "0" if BACKEND == "cpu" else "auto",
                            "--threads",
                            "2",
                            "--inference-mode",
                            mode,
                            "--latent-steps",
                            "2",
                            "--loop-passes",
                            "3",
                        ]
                        result = subprocess.run(command, capture_output=True, timeout=45)
                        self.assertEqual(result.returncode, 0, result.stderr[-1000:].decode(errors="replace"))
                        data = json.loads(result.stdout)
                        self.assertEqual(data["positions"], len(prompt) + steps + 2)
                        self.assertEqual(data["inference"]["passes"], passes)
                        self.assertEqual(data["inference"]["latent_steps"], steps)
                        np.testing.assert_allclose(data["logits"], expected, atol=4e-4, rtol=2e-3)
                # Exercise actual packed operators and biases for each supported
                # GGUF family, including GPT-2's transposed Conv1D projections.
                from littlebit_runtime.packing import initialize_gguf
                packed = root / "packed.gguf"
                initialize_gguf(path, packed, lambda *_: None)
                command[2] = str(packed)
                result = subprocess.run(command, capture_output=True, timeout=45)
                self.assertEqual(result.returncode, 0, result.stderr[-1000:].decode(errors="replace"))
                trace = json.loads(result.stdout)
                self.assertEqual(trace["inference"]["mode"], "both")
                self.assertTrue(np.isfinite(trace["logits"]).all())
                self.assertFalse(np.allclose(trace["logits"], data["logits"]))
