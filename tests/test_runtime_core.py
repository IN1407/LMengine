"""Cross-check Rust policies with the portable path, including adversarial inputs."""

from pathlib import Path
import random
import tempfile
import unittest

from littlebit_runtime import runtime_core as core
from littlebit_runtime.parameters import validate_params


class RuntimeTests(unittest.TestCase):
    @unittest.skipUnless(core.native, "Rust extension not built")
    def test_generation_uses_only_supported_options_and_matches_python(self):
        from littlebit_runtime.parameters import (
            DEFAULT_PARAMS,
            _generation_python,
            translate_generation_payload,
        )

        rng = random.Random(927)
        for _ in range(120):
            params = dict(
                DEFAULT_PARAMS,
                n_keep=-1,
                stop=["€", "end"],
                enable_thinking=False,
                system_prompt="private instructions",
                optimization="memory",
                inference_mode="both",
            )
            params.update(
                {
                    "max_tokens": rng.choice([-1, 256]),
                    "seed": rng.choice([-1, 0, 33]),
                    "repeat_last_n": rng.choice([-1, 0, 4]),
                    "repeat_penalty": rng.choice([1.0, 1.2]),
                    "presence_penalty": rng.choice([0.0, 0.3]),
                    "frequency_penalty": rng.choice([-0.1, 0.0]),
                    "xtc_probability": rng.choice([0.0, 0.5]),
                }
            )
            params = validate_params({k: v for k, v in params.items() if rng.randrange(5) > 0})
            ctx, prompt = rng.choice([None, 16384, 4]), rng.choice([None, 8])
            for backend in ("gguf", "mlx", "hf", "torch", "coconut"):
                actual = translate_generation_payload(
                    params, backend=backend, context_length=ctx, prompt_tokens=prompt
                )
                self.assertEqual(actual, _generation_python(params, backend, ctx, prompt))
                self.assertTrue({"system_prompt", "optimization", "inference_mode"}.isdisjoint(actual))
                if "stop" in params:
                    self.assertIsNot(actual["stop"], params["stop"])

    def test_shard_sets_are_bounded_and_match_fallback(self):
        paths = [
            "nested/猫-00003-of-00003.gguf",
            "nested/猫-00002-of-00003.gguf",
            "nested/猫-00001-of-00003.gguf",
            "nested/猫-00001-of-00003.gguf",
            "lost-00002-of-99999.gguf",
            "bad-00000-of-00001.gguf",
            "plain.gguf",
            "mmproj.gguf",
            "nested/MTP-test.gguf",
        ]
        expected = [
            ("bad-00000-of-00001.gguf", False),
            ("lost-00002-of-99999.gguf", False),
            ("nested/猫-00001-of-00003.gguf", True),
            ("plain.gguf", True),
        ]
        self.assertEqual(core.gguf_sets_python(paths), expected)
        self.assertEqual(core.gguf_sets(paths), expected)

    def test_impossible_native_sizes_are_rejected_in_the_gateway(self):
        for key in (
            "context_length",
            "max_tokens",
            "max_input_tokens",
            "gpu_layers",
            "threads",
            "temperature",
        ):
            with self.assertRaises(ValueError, msg=key):
                validate_params({key: 10**500})

    def test_optimization_contract(self):
        for name in ("off", "memory", "prefill", "repeat"):
            self.assertEqual(validate_params({"optimization": name}), {"optimization": name})
        for value in ("anything", "speed --host 0.0.0.0", 1, False):
            with self.assertRaises(ValueError):
                validate_params({"optimization": value})
        repeat = core.profile("repeat", 4096, 16384)
        self.assertEqual(repeat["spec_type"], "ngram-mod")
        self.assertLessEqual(repeat["n_min"], repeat["n_max"])
        self.assertEqual(core.profile("off", 4096, 8192), {})
        self.assertLessEqual(core.profile("memory", 4096, 4096)["cache_mib"], 128)
        self.assertLessEqual(core.profile("prefill", 1024, 4096)["ubatch_size"], 1024)

    def test_scan_and_rust_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for item in (
                "sub/config.json",
                "sub/model.safetensors",
                ".incomplete/test.gguf",
                "weights.gguf",
                "weights.bin",
                "unused.txt",
                "nested/模型.gguf",
            ):
                file = root / item
                file.parent.mkdir(exist_ok=True)
                file.touch()
            expected = core.scan_python(root)
            self.assertEqual(
                expected,
                (["nested/模型.gguf", "weights.gguf"], ["sub/config.json"], ["sub/model.safetensors"]),
            )
            self.assertEqual(core.scan(root), expected)

    @unittest.skipUnless(core.native, "Rust extension not built")
    def test_header_and_sign_packing_match_reference(self):
        from unittest.mock import patch
        import gguf
        import numpy as np
        from littlebit_runtime.convert import q1_blocks
        from littlebit_runtime.ssd import metadata

        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "metadata.gguf"
            writer = gguf.GGUFWriter(file, "qwen3")
            writer.add_context_length(2048)
            writer.add_embedding_length(512)
            writer.add_head_count(8)
            writer.add_head_count_kv(4)
            writer.add_block_count(3)
            writer.add_array("tokenizer.ggml.tokens", ["🪐", "x", "ordinary"])
            writer.add_tensor("blk.0.ffn_up.lb_u", np.ones((2, 2), dtype=np.float32))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            header = metadata(file)
            self.assertEqual((header["context"], header["key_dim"], header["kv_heads"]), (2048, 64, 4))
            with patch.object(core, "native", None):
                self.assertEqual(metadata(file), header)
        rng = np.random.default_rng(45)
        for shape in ((1, 1), (2, 3), (4, 4), (8, 17), (42, 56)):
            words = rng.integers(0, 2**32, size=shape, dtype=np.uint32)
            result = q1_blocks(words)
            with patch.object(core, "native", None):
                np.testing.assert_array_equal(result, q1_blocks(words))

    @unittest.skipUnless(core.native, "Rust extension not built")
    def test_rust_policies_match_reference(self):
        rng = random.Random(3728)
        for _ in range(500):
            args = (
                rng.choice(["off", "memory", "prefill", "repeat"]),
                rng.randint(1, 131072),
                rng.randint(0, 131072),
            )
            self.assertEqual(core.profile(*args), core.profile_python(*args))
            # request (chat model ID, slot or -1 for chat, reservation or zero)
            queue = [(str(rng.randrange(5)), rng.choice([-1, 2, 3]), rng.randint(0, 5)) for _ in range(8)]
            slots = [
                (str(rng.randrange(5)) if rng.choice([True, False]) else "", rng.randint(0, 5))
                for _ in range(4)
            ]
            self.assertEqual(core.choose(queue, slots, 2), core.choose_python(queue, slots, 2))
