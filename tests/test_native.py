"""Exercise public libllama with packed LittleBit weights and compare to HF float logits."""
import json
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
GPU_LAYERS = os.environ.get("LITTLEBIT_TEST_GPU_LAYERS", "0")


@unittest.skipUnless(LIB.is_dir() and shutil.which("c++"), "build the shared native runtime first")
class NativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.path = Path(cls.temp.name)
        cls.driver = cls.path / "native-logits"
        subprocess.run([
            "c++", "-std=c++17", str(ROOT / "tests/native_logits.cpp"),
            "-I", str(ROOT / "llama.cpp/include"), "-I", str(ROOT / "llama.cpp/ggml/include"),
            "-L", str(LIB), "-lllama", f"-Wl,-rpath,{LIB}", "-o", str(cls.driver),
        ], check=True)

    def logits(self, model, adapter=None):
        result = subprocess.run(
            [str(self.driver), str(model), GPU_LAYERS] + ([str(adapter)] if adapter else []),
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
        return np.frombuffer(result.stdout, np.float32).reshape(4, 32)

    @staticmethod
    def vocab_for_ids(converter):
        converter.gguf_writer.add_tokenizer_model("none")
        converter.gguf_writer.add_vocab_size(32)

    def write_checkpoint(self, reference, names, rng):
        import torch
        from safetensors.numpy import save_file

        state = {k: v.numpy().copy() for k, v in reference.state_dict().items()}
        for name in names:
            out, inputs = state.pop(name + ".weight").shape
            dense = np.zeros((out, inputs), dtype="float32")
            for rank, suffix in [(11, ""), (7, "_R")]:
                u = rng.choice([-1., 1.], (out, rank)).astype("float32")
                v = rng.choice([-1., 1.], (rank, inputs)).astype("float32")
                u1, u2, v1, v2 = [
                    rng.uniform(0.2, 0.6, n).astype("float32")
                    for n in (out, rank, rank, inputs)
                ]
                dense += (u * u1[:, None] * u2) @ (v * v1[:, None] * v2)
                for key, val in zip(["U", "V", "u1", "u2", "v1", "v2"], [u, v, u1, u2, v1, v2]):
                    state[name + "." + key + suffix] = val
            reference.get_submodule(name).weight.data.copy_(torch.from_numpy(dense))
        reference.config.architectures = [type(reference).__name__]
        (self.path / "config.json").write_text(json.dumps(reference.config.to_dict()))
        save_file(state, self.path / "model.safetensors")

    def test_grouped_qk_rope(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
        from littlebit_runtime.convert import convert

        sys.path.insert(0, str(ROOT / "llama.cpp"))
        from conversion import get_model_class
        ids = torch.tensor([[2, 13, 11, 5]])
        for cf, factory in [(LlamaConfig, LlamaForCausalLM), (Qwen3Config, Qwen3ForCausalLM)]:
            with self.subTest(model=factory.__name__):
                torch.manual_seed(73)
                cfg = cf(
                    vocab_size=32, hidden_size=64, head_dim=16, intermediate_size=96,
                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                    max_position_embeddings=64,
                )
                ref = factory(cfg).eval()
                # Nonuniform head-norm weights detect Qwen3 layout/ordering mistakes.
                if cfg.model_type == "qwen3":
                    for layer in ref.model.layers:
                        layer.self_attn.q_norm.weight.data.uniform_(0.5, 1.5)
                        layer.self_attn.k_norm.weight.data.uniform_(0.5, 1.5)
                self.write_checkpoint(ref, [
                    "model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj",
                    "model.layers.1.self_attn.o_proj", "model.layers.0.mlp.down_proj",
                ], np.random.default_rng(56))
                expected = ref(ids).logits.detach().numpy()[0]
                converter = get_model_class(factory.__name__)
                with patch.object(converter, "set_vocab", self.vocab_for_ids):
                    for packed in (False, True):
                        output = self.path / f"{cfg.model_type}-{packed}.gguf"
                        convert(self.path, output, packed=packed, outtype="f32")
                        np.testing.assert_allclose(
                            self.logits(output), expected, atol=6e-3 if packed else 2e-4, rtol=0.01,
                        )

    def test_opt_packed_dense_and_adapter(self):
        import torch
        import gguf
        from transformers import OPTConfig, OPTForCausalLM
        from littlebit_runtime.convert import convert

        sys.path.insert(0, str(ROOT / "llama.cpp"))
        from conversion.opt import OPTModel

        ids = torch.tensor([[2, 13, 11, 5]])
        for pre_norm in (False, True):
            with self.subTest(pre_norm=pre_norm):
                torch.manual_seed(345)
                config = OPTConfig(
                    hidden_size=32, word_embed_proj_dim=16, ffn_dim=48, vocab_size=32,
                    num_hidden_layers=2, num_attention_heads=4, do_layer_norm_before=pre_norm,
                    max_position_embeddings=32,
                )
                reference = OPTForCausalLM(config).eval()
                rng = np.random.default_rng(14)
                self.write_checkpoint(reference, [
                    "model.decoder.project_in", "model.decoder.project_out",
                    "model.decoder.layers.0.fc1", "model.decoder.layers.0.self_attn.v_proj",
                ], rng)
                expected = reference(ids).logits.detach().numpy()[0]
                with patch.object(OPTModel, "set_vocab", self.vocab_for_ids):
                    for packed in (False, True):
                        output = self.path / f"opt-{pre_norm}-{packed}.gguf"
                        convert(self.path, output, packed=packed, outtype="f32")
                        np.testing.assert_allclose(
                            self.logits(output), expected, atol=4e-3 if packed else 1e-4, rtol=0.01,
                        )
                name = "model.decoder.layers.0.fc1"
                layer = reference.get_submodule(name)
                a = rng.normal(0, 0.2, (2, layer.in_features)).astype("float32")
                b = rng.normal(0, 0.2, (layer.out_features, 2)).astype("float32")
                adapter = self.path / "test-lora.gguf"
                writer = gguf.GGUFWriter(adapter, "opt")
                writer.add_type("adapter")
                writer.add_string("adapter.type", "lora")
                writer.add_float32("adapter.lora.alpha", 2)
                writer.add_tensor("blk.0.ffn_up.weight.lora_a", a)
                writer.add_tensor("blk.0.ffn_up.weight.lora_b", b)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()
                layer.weight.data += torch.from_numpy(b @ a)
                adapted = reference(ids).logits.detach().numpy()[0]
                self.assertGreater(abs(expected - adapted).max(), 1e-4)
                np.testing.assert_allclose(self.logits(output, adapter), adapted, atol=4e-3, rtol=0.01)
