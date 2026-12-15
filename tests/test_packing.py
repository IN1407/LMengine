"""LittleBit actions publish new weights atomically and leave source files alone."""

from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import gguf
import numpy as np

from littlebit_runtime import packing
from littlebit_runtime.ssd import metadata
from littlebit_runtime.web import Engine, Model


def tiny_gguf(path):
    writer = gguf.GGUFWriter(path, "llama")
    writer.add_context_length(128)
    writer.add_name("fixture")
    writer.add_array("tokenizer.ggml.tokens", ["a", "b"])
    rng = np.random.default_rng(1)
    writer.add_tensor("blk.0.attn_q.weight", rng.standard_normal((64, 64)).astype(np.float16))
    writer.add_tensor("blk.0.attn_norm.weight", np.arange(64, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


class PackingTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.base = Path(td.name).resolve()
        self.store = self.base / "models"
        self.source = self.base / "external"
        self.source.mkdir()
        self.file = self.source / "tiny.gguf"
        tiny_gguf(self.file)
        self.engine = Engine(self.store, "cpu", 256)
        self.addCleanup(self.engine.shutdown)
        data = self.engine.folder_status({"action": "add", "path": str(self.source)})
        self.ident = data["selection"][0]

    def wait(self):
        deadline = time.monotonic() + 50
        while time.monotonic() < deadline:
            job = self.engine.packing.status()
            if job["status"] != "running":
                return job
            time.sleep(0.04)
        self.fail("One-click conversion did not finish")

    def test_one_click_dense_to_packed_cache_and_selection(self):
        original = self.file.read_bytes()
        model = self.engine.library[self.ident]
        self.assertEqual(model.describe()["packing"]["action"], "initialize")
        first = self.engine.packing.start(self.ident)
        self.assertEqual(first["status"], "running")
        self.assertEqual(self.engine.packing.start(self.ident)["model"], self.ident)
        job = self.wait()
        self.assertEqual(job["status"], "done", job)
        self.assertTrue(job["experimental"])
        output = self.engine.library[job["output"]]
        self.assertTrue(output.path.is_relative_to(self.store))
        self.assertEqual(output.describe()["packing"]["action"], "use")
        self.assertTrue(metadata(output.path)["littlebit"])
        self.assertTrue(metadata(output.path)["experimental"])
        reader = gguf.GGUFReader(output.path)
        tensors = {t.name: t for t in reader.tensors}
        self.assertEqual(reader.get_field("tokenizer.ggml.tokens").contents(), ["a", "b"])
        self.assertNotIn("blk.0.attn_q.weight", tensors)
        for key in ("u", "v", "u_r", "v_r"):
            self.assertEqual(tensors["blk.0.attn_q.lb_" + key].tensor_type, gguf.GGMLQuantizationType.Q1_0)
        np.testing.assert_array_equal(tensors["blk.0.attn_norm.weight"].data, np.arange(64))
        stamp = output.path.stat().st_mtime_ns
        self.assertEqual(self.engine.packing.start(output.id)["output"], output.id)
        self.engine.packing.start(self.ident)
        self.assertEqual(self.wait()["output"], output.id)
        self.assertEqual(output.path.stat().st_mtime_ns, stamp)
        self.assertEqual(list(self.source.iterdir()), [self.file])
        self.assertEqual(self.file.read_bytes(), original)

    def test_cancel_never_publishes_partial_output(self):
        self.engine.packing.start(self.ident)
        self.engine.packing.cancel()
        self.assertEqual(self.wait()["status"], "cancelled")
        self.assertFalse(list(self.store.rglob("*.gguf")))
        self.assertTrue(self.file.exists())

    def test_replaced_source_directory_or_invalid_index_cannot_start_a_job(self):
        moved = self.base / "renamed"
        self.source.rename(moved)
        try:
            self.source.symlink_to(moved, target_is_directory=True)
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.assertRaisesRegex(ValueError, "symbolic links"):
            self.engine.packing.start(self.ident)
        (moved / "model.safetensors").touch()
        (moved / "bad.index.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "Invalid shard index"):
            packing._fingerprint(moved, "initialize")
        self.assertEqual(self.engine.packing.status()["status"], "idle")

    def test_reject_unavailable_unknown_source_and_destination_link(self):
        with self.assertRaises(ValueError):
            self.engine.packing.start("../../elsewhere")
        other = Model("reference/r", "other", "torch-cpu", self.source, architecture="ouro")
        self.assertEqual(packing.describe(other)["action"], "unavailable")
        try:
            (self.store / "LittleBit").symlink_to(self.source, target_is_directory=True)
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.assertRaises(ValueError):
            self.engine.packing.start(self.ident)
        self.assertEqual(list(self.source.iterdir()), [self.file])

    def test_dense_hf_and_already_trained_export(self):
        import torch
        from safetensors.numpy import save_file
        from transformers import LlamaConfig, LlamaForCausalLM

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llama.cpp"))
        from conversion import get_model_class
        from littlebit_runtime.convert import convert

        def vocab(writer):
            writer.gguf_writer.add_tokenizer_model("none")
            writer.gguf_writer.add_vocab_size(32)

        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        ).eval()
        model.save_pretrained(self.source)
        trained = self.base / "trained.gguf"
        initialized = self.base / "initialized.gguf"
        with patch.object(get_model_class("LlamaForCausalLM"), "set_vocab", vocab):
            packing.initialize_hf(self.source, initialized, lambda *_: None)
            self.assertTrue(metadata(initialized)["experimental"])
            state = {k: v.numpy().copy() for k, v in model.state_dict().items()}
            key = "model.layers.0.self_attn.q_proj"
            factors = packing.decompose(torch.tensor(state.pop(key + ".weight")))
            for i, (u, v, u1, u2, v1, v2) in enumerate(factors):
                for name, value in zip(("U", "V", "u1", "u2", "v1", "v2"), (u, v, u1, u2, v1, v2)):
                    state[f"{key}.{name}" + ("_R" if i else "")] = value.numpy()
            save_file(state, self.source / "model.safetensors")
            (self.source / "littlebit_config.json").write_text("{}")
            self.engine.refresh_library()
            src = next(m for m in self.engine.library.values() if m.path == self.source)
            self.assertEqual(src.describe()["packing"]["action"], "export")
            convert(self.source, trained, packed=True, use_temp_file=True)
            self.assertTrue(metadata(trained)["littlebit"])
            self.assertFalse(metadata(trained)["experimental"])
