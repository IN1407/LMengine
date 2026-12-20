"""Portable profiles never activate CUDA-only options. The CUDA path needs explicit proof."""

from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

from littlebit_runtime import apple, betelgeuse, modes, runtime_core as core
from littlebit_runtime.parameters import SettingsStore, split_load_options, validate_params
from littlebit_runtime.web import Engine, Model, WorkerSlot


class ProfileTests(unittest.TestCase):
    def test_combined_profiles_persist_and_share_a_worker_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SettingsStore(Path(tmp))
            store.set_model_params("chat", "test", {"optimization": ["memory", "repeat", "prefill"]})
            store.set_model_params("server", "test", {"optimization": "prefill+memory+repeat"})
            store = SettingsStore(Path(tmp))
            for scope in ("chat", "server"):
                saved = store.get_model_params(scope, "test")
                self.assertEqual(saved, {"optimization": "repeat+prefill+memory"})
                options = split_load_options(saved, 4096)[3]
                self.assertEqual(options, saved)
                plan = core.profile(options["optimization"], 4096, 32768)
                self.assertEqual(plan["cache_mib"], 128)
                self.assertEqual(plan["ubatch_size"], 2048)
                for backend in ("cpu", "metal", "cuda"):
                    flags = core.native_flags(backend, {**plan, **options})
                    self.assertEqual(flags[flags.index("-ctk") + 1], "q8_0")
                    self.assertEqual(flags[flags.index("--spec-type") + 1], "ngram-mod")
            self.assertEqual(validate_params({"optimization": []}), {"optimization": "off"})

    def test_combined_profile_conflicts_are_rejected(self):
        for value in ("off+prefill", "repeat+unknown", ["basinkv", "memory"], "memory+repeat+basinkv"):
            with self.assertRaises(ValueError):
                validate_params({"optimization": value})
        cuda = Model("gguf/x", "test", "cuda", Path("x.gguf"))
        with self.assertRaisesRegex(ValueError, "CUDA"):
            modes.validate_load(cuda, {"optimization": "repeat+basinkv"}, False)
        with self.assertRaisesRegex(ValueError, "Flash"):
            modes.validate_load(cuda, {"optimization": "repeat+memory", "flash_attn": "off"}, False)

    def test_apple_profiles_and_shared_context(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(apple.sys, "platform", "darwin"), \
                patch.object(apple.platform, "machine", return_value="arm64"), \
                patch.dict(os.environ, LMENGINE_DISABLE_RUST="0"):
            root = Path(tmp)
            (root / "config.json").write_text('{"model_type":"qwen4_moe"}')
            model = Model("mlx/test", "test", "mlx", root, architecture="qwen4_moe", native_context=1048576)
            self.assertEqual(model.describe()["optimizations"], ["off", "memory", "prefill", "repeat", "basinkv"])
            for profile in apple.PROFILES:
                options = {"optimization": profile}
                modes.validate_load(model, options, False)
                self.assertTrue(apple.handles(model, profile))
                with self.assertRaisesRegex(ValueError, "SSD"):
                    modes.validate_load(model, options, True)
                with self.assertRaisesRegex(ValueError, "KV cache bits"):
                    modes.validate_load(model, dict(options, kv_bits=8), False)
            with patch.object(apple, "_capacity", return_value=65536):
                engine = Engine(root, "metal")
                options = engine.load_options(model, {"optimization": "memory", "max_tokens": -1})
                self.assertEqual(options["context_length"], 65536)
                slot = WorkerSlot(4096)
                slot.pool.validate(slot, model, False, None, options)
                with self.assertRaisesRegex(ValueError, "65,536"):
                    slot.pool.validate(slot, model, False, None, dict(options, context_length=131072))
                engine.shutdown()
            with patch.dict(os.environ, LMENGINE_DISABLE_RUST="1"):
                self.assertEqual(model.describe()["optimizations"], ["off"])
            for extra in ({"variant_mode": "loop"}, {"overlay": root}, {"architecture": "unknown"}):
                self.assertEqual(Model(**{**vars(model), **extra}).describe()["optimizations"], ["off"])

    def test_metal_basin_never_uses_cuda(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(apple.sys, "platform", "darwin"), \
                patch.object(apple.platform, "machine", return_value="arm64"), \
                patch.dict(os.environ, LMENGINE_DISABLE_RUST="0"), \
                patch.object(betelgeuse, "verify", side_effect=AssertionError("CUDA called")):
            path = Path(tmp) / "model.gguf"
            path.touch()
            model = Model("gguf/test", "test", "metal", path, architecture="llama")
            options = {"optimization": "basinkv"}
            self.assertIn("basinkv", model.describe()["optimizations"])
            modes.validate_load(model, options, False)
            with self.assertRaisesRegex(ValueError, "cache_type_k"):
                modes.validate_load(model, dict(options, cache_type_k="f16"), False)
            command = apple.command(model, "basinkv", 4096, 1234, options)
            self.assertIn("--managed", command)
            self.assertIn(str(apple.LAUNCHER), command)
            self.assertFalse(apple.handles(model, "memory"))

    def test_default_and_explicit_worker_args(self):
        for name in ("off", "repeat", "prefill", "memory", "basinkv"):
            for ctx in (512, 8192, 32768, 32769, 262144, 524288):
                with self.subTest(name=name, ctx=ctx):
                    plan = core.profile(name, ctx, 16384)
                    self.assertEqual(plan, core.profile_python(name, ctx, 16384))
                    plan.update(optimization=name, threads=3)
                    args = core.native_flags("cuda", plan)
                    self.assertEqual(args, core.flags_python("cuda", plan))
                    self.assertEqual(args[args.index("-t") + 1], "3")
                    self.assertEqual("--spec-type" in args, name == "repeat")
                    self.assertEqual("--kv-host-mib" in args, name == "basinkv")
                    self.assertEqual("--moe-cache-mib" in args, name == "basinkv")
                    self.assertEqual("--cont-batching" in args, name != "basinkv")
                    if name == "off":
                        self.assertNotIn("-ctk", args)
                        self.assertNotIn("--cache-ram", args)
        for args in [("basinkv", 128, 16384), ("basinkv", 8192, 8192), ("basinkv", 1048576, 65536)]:
            with self.assertRaises(ValueError):
                core.profile(*args)

    def test_unsupported_profiles(self):
        gguf = Model("gguf/test", "test", "metal", Path("test.gguf"), architecture="llama")
        with self.assertRaisesRegex(ValueError, "CUDA"):
            modes.validate_load(gguf, validate_params({"optimization": "basinkv"}), False)
        with self.assertRaisesRegex(ValueError, "Flash"):
            modes.validate_load(gguf, {"optimization": "memory", "flash_attn": "off"}, False)
        with self.assertRaisesRegex(ValueError, "cache overrides"):
            modes.validate_load(gguf, {"optimization": "memory", "cache_type_v": "f16"}, False)
        for profile in ("repeat", "memory", "prefill"):
            with self.assertRaisesRegex(ValueError, "SSD"):
                modes.validate_load(gguf, {"optimization": profile}, True)
            hf = Model("transformers/x", "x", "hf-cpu", Path("x"), architecture="llama")
            with self.assertRaisesRegex(ValueError, "GGUF"):
                modes.validate_load(hf, {"optimization": profile}, False)
        self.assertNotIn("basinkv", gguf.describe()["optimizations"])

    def test_cuda_model_and_executable_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path = root / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            path.touch()
            binary = root / "bel-server"
            binary.touch(mode=0o700)
            model = Model("gguf/" + path.name, "qwen4", "cuda", path, architecture="qwen4exp")
            with (
                patch.object(betelgeuse.sys, "platform", "linux"),
                patch.object(betelgeuse.platform, "machine", return_value="x86_64"),
                patch.object(core, "memory_mib", return_value=16000),
                patch.dict(os.environ, {betelgeuse.SERVER_ENV: str(binary), "CUDA_VISIBLE_DEVICES": "0"}),
                patch.object(betelgeuse.shutil, "which", return_value="nvidia-smi"),
                patch.object(betelgeuse, "_query") as query,
            ):
                with self.assertRaisesRegex(ValueError, "PLE"):
                    betelgeuse.verify(model, {})
                betelgeuse.companion(path).touch()
                self.assertIn("basinkv", model.describe()["optimizations"])
                query.assert_not_called()
                with self.assertRaisesRegex(ValueError, "manual"):
                    betelgeuse.verify(model, {"batch_size": 1024})
                for hardware in [
                    "0, GPU-A, 8.6, 8192, 580.1",
                    "0, GPU-A, 8.6, 12288, 520.0",
                    "0, GPU-A, 7.5, 12288, 580.1",
                    "",
                    "1, GPU-A, 8.6, 12288, 580.1",
                ]:
                    query.side_effect = [hardware]
                    with self.assertRaises(ValueError):
                        betelgeuse.verify(model, {})
                card = "0, GPU-A, 8.6, 12288, 580.1"
                query.side_effect = [card, "--help --model"]
                with self.assertRaisesRegex(ValueError, "binary"):
                    betelgeuse.verify(model, {})
                valid = "nvfp4 " + " ".join(betelgeuse.REQUIRED_FLAGS)
                query.side_effect = [card, valid, "Available devices: CPU"]
                with self.assertRaisesRegex(ValueError, "CUDA0"):
                    betelgeuse.verify(model, {})
                query.side_effect = [card, valid, "Available devices:\n  CUDA0: NVIDIA RTX 3060"]
                self.assertEqual(betelgeuse.verify(model, {}), binary)
                betelgeuse._probe.cache_clear()
