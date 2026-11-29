"""Tests for checkpoint layout details used by both inference backends."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from littlebit_runtime.checkpoint import Checkpoint


def stored_words(matrix):
    # A scalar encoder independent of the NumPy unpack/pack code under test.
    words = np.zeros((len(matrix), (matrix.shape[1] + 31) // 32), dtype="<u4")
    for row, column in zip(*np.nonzero(matrix < 0)):
        words[row, column // 32] |= 1 << int(column % 32)
    return words.view("<i4")


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "config.json").write_text('{"model_type":"llama"}')
        self.rng = np.random.default_rng(42)
        self.data = {"linear.bias": np.zeros(5, np.float16),
                     "linear._split_dim_final": np.array(8, np.int64)}
        self.expected = np.zeros((5, 35), dtype=np.float32)

    def add_factor(self, suffix, rank, packed):
        u = self.rng.uniform(-1, 1, (5, rank)).astype(np.float32)
        v = self.rng.uniform(-1, 1, (rank, 35)).astype(np.float32)
        v[:, 0] = 0  # zero maps to +1
        v[:, 31] = -1  # the sign bit of an int32 word
        for label, latent in (("U", u), ("V", v)):
            name = "linear." + label + suffix
            if packed:
                self.data[name + "_packed"] = stored_words(latent)
                self.data[name + "_shape"] = np.array(latent.shape, dtype=np.int64)
            else:
                self.data[name] = latent
        scales = []
        for name, dim in (("u1", 5), ("u2", rank), ("v1", rank), ("v2", 35)):
            scale = self.rng.uniform(-2, 2, dim).astype(np.float32)
            self.data["linear." + name + suffix] = scale[None, :]
            scales.append(scale)
        u1, u2, v1, v2 = scales
        su = np.where(u < 0, -1, 1)
        sv = np.where(v < 0, -1, 1)
        self.expected += (su * u1[:, None] * u2) @ (sv * v1[:, None] * v2)

    def store(self):
        save_file(self.data, self.root / "model.safetensors")

    def test_packed_shards_and_residual(self):
        self.add_factor("", 8, True)
        self.add_factor("_R", 3, True)
        weight_map = {}
        for i in (0, 1):
            names = list(self.data)[i::2]
            filename = f"weights-{i}.safetensors"
            save_file({key: self.data[key] for key in names}, self.root / filename)
            weight_map.update(dict.fromkeys(names, filename))
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
        cp = Checkpoint(self.root)
        self.assertEqual(cp.projections, ("linear",))
        self.assertEqual(cp.tensor_names, ("linear.bias",))
        self.assertEqual(cp.dtype("linear.bias"), "F16")
        self.assertEqual(len(cp.factors("linear")), 2)
        np.testing.assert_allclose(cp.dense_weight("linear"), self.expected, atol=2e-5)

    def test_legacy_latents(self):
        self.add_factor("", 8, False)
        self.store()
        cp = Checkpoint(self.root)
        part, = cp.factors("linear")
        np.testing.assert_array_equal(part.v, stored_words(self.data["linear.V"]).view("<u4"))
        np.testing.assert_allclose(cp.dense_weight("linear"), self.expected, atol=2e-5)

    def test_partial_residual_fails(self):
        self.add_factor("", 8, True)
        self.data["linear.u2_R"] = np.ones(8, np.float32)
        self.store()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            Checkpoint(self.root)

    def test_bad_packed_dimensions_fail(self):
        self.add_factor("", 8, True)
        self.data["linear.V_packed"] = np.ones((8, 1), np.int32)
        self.store()
        with self.assertRaisesRegex(ValueError, "linear.V: expected 32-bit"):
            Checkpoint(self.root).factors("linear")

    def test_bin_bfloat16(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch reader")
        self.add_factor("", 8, True)
        data = {k: torch.from_numpy(v) for k, v in self.data.items()}
        data["embed.weight"] = torch.tensor([[-1.0, 0.5, 2.0]], dtype=torch.bfloat16)
        torch.save(data, self.root / "pytorch_model.bin")
        cp = Checkpoint(self.root)
        self.assertEqual(cp.dtype("embed.weight"), "BF16")
        np.testing.assert_array_equal(cp.tensor("embed.weight", bf16_bits=True), [[0xbf80, 0x3f00, 0x4000]])
        np.testing.assert_array_equal(cp.tensor("embed.weight"), [[-1.0, 0.5, 2.0]])
        np.testing.assert_allclose(cp.dense_weight("linear"), self.expected, atol=2e-5)
