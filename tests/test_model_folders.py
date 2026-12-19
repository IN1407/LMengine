"""External model folders are read-only sources, never alternative settings stores."""

from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

from littlebit_runtime.web import Engine, Handler


class ModelFolderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.store = self.root / "main"
        self.other = self.root / "second library"
        for folder in (self.store, self.other):
            folder.mkdir()
            (folder / "model.gguf").touch()
        self.engine = Engine(self.store, "cpu", 256)
        self.addCleanup(self.engine.shutdown)
        self.gateway = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.gateway.engine = self.engine
        thread = threading.Thread(target=self.gateway.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.gateway.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.gateway.shutdown)

    def call(self, body=None, origin=None, endpoint="/api/folders"):
        conn = HTTPConnection("127.0.0.1", self.gateway.server_port, timeout=15)
        try:
            headers = {"Content-Type": "application/json"}
            if origin:
                headers["Origin"] = origin
            conn.request(
                "GET" if body is None else "POST",
                endpoint,
                json.dumps(body) if body is not None else None,
                headers,
            )
            res = conn.getresponse()
            return res.status, json.loads(res.read())
        finally:
            conn.close()

    def test_add_refresh_persist_remove_and_collision(self):
        payload = {"action": "add", "path": str(self.other)}
        self.assertEqual(self.call(payload, "https://other.example")[0], 403)
        self.assertEqual(len(self.engine.library), 1)
        self.assertEqual(self.call(payload)[0], 200)
        self.assertEqual(self.call(payload)[0], 200)
        self.assertEqual(len(self.engine.library), 2)
        self.assertIn("gguf/model.gguf", self.engine.library)
        key = next(i for i, m in self.engine.library.items() if m.path.parent == self.other)
        self.assertTrue(key.startswith("gguf/"))
        self.assertNotIn(str(self.other), key)
        self.engine.settings.set_model_params("chat", key, {"temperature": 0.25})
        other = Engine(self.store, "cpu", 256)
        self.addCleanup(other.shutdown)
        self.assertIn(key, other.library)
        self.assertEqual(other.settings.get_model_params("chat", key)["temperature"], 0.25)
        (self.other / "new.gguf").touch()
        self.engine.refresh_library()
        self.assertEqual(len(self.engine.library), 3)
        self.assertEqual(self.call({"action": "remove", "path": str(self.other)})[0], 200)
        self.assertEqual(list(self.engine.library), ["gguf/model.gguf"])
        self.assertEqual(sorted(p.name for p in self.other.iterdir()), ["model.gguf", "new.gguf"])

    def test_missing_paths_and_root_overlap(self):
        for path in (
            None,
            "",
            5,
            ".",
            "/",
            str(self.root),
            str(self.store / "model.gguf"),
            str(self.root / "missing"),
        ):
            self.assertEqual(self.call({"action": "add", "path": path})[0], 400, path)
        self.assertEqual(self.call({"action": "remove", "path": str(self.store)})[0], 400)
        self.assertEqual(len(self.engine.library), 1)

    def test_nested_checkpoint_and_untrusted_code(self):
        model = self.other / "HF model"
        model.mkdir()
        (model / "model.safetensors").touch()
        (model / "config.json").write_text('{"model_type":"llama"}')
        (model / "modeling_llama.py").write_text('raise RuntimeError("must not import")')
        self.assertEqual(self.call({"action": "add", "path": str(model)})[0], 200)
        hf = next(m for m in self.engine.library.values() if m.path == model)
        self.assertTrue(hf.available)
        self.assertIn("both", hf.describe()["modes"])
        self.assertNotIn("/.", hf.id)
        self.assertEqual(self.call({"action": "add", "path": str(self.other)})[0], 400)

    def test_escaped_symlink_and_missing_external_disk(self):
        try:
            (self.other / "escape.gguf").symlink_to(self.store / "model.gguf")
        except OSError:
            self.skipTest("symlink creation unavailable")
        self.assertEqual(self.call({"action": "add", "path": str(self.other)})[0], 200)
        self.assertFalse(any("escape" in k for k in self.engine.library))
        self.other.rename(self.root / "offline")
        self.engine.refresh_library()
        self.assertEqual(list(self.engine.library), ["gguf/model.gguf"])
        self.assertEqual(self.call({"action": "remove", "path": str(self.other)})[0], 200)

    def test_reference_adapter_keeps_priority_for_littlebit_weights(self):
        (self.other / "config.json").write_text('{"model_type":"hgrn2", "quant_mod":"LittleBitLinear"}')
        (self.other / "model.safetensors").touch()
        self.assertEqual(self.call({"action": "add", "path": str(self.other)})[0], 200)
        item = next(m for m in self.engine.library.values() if m.path == self.other)
        self.assertTrue(item.available)
        self.assertEqual(item.backend, "torch-cpu")
        self.assertTrue(item.littlebit)

    def test_bad_metadata_cannot_disable_other_folders(self):
        for path in (self.other, self.store):
            (path / "model.safetensors").touch()
            (path / "config.json").write_bytes(b"\xff")
            (path / "tokenizer_config.json").write_bytes(b"\xff")
        self.assertEqual(self.call({"action": "add", "path": str(self.other)})[0], 200)
        self.assertEqual(sum(m.available for m in self.engine.library.values()), 2)
        unavailable = [m.reason for m in self.engine.library.values() if not m.available]
        self.assertEqual(len(unavailable), 2)
        self.assertTrue(all("Invalid config" in reason for reason in unavailable))

    def test_external_custom_adapter_is_never_imported(self):
        (self.other / "config.json").write_text('{"model_type": "gemma4"}')
        (self.other / "coconut_config.json").write_text('{"latent_steps":1,"requires_custom_inference":true}')
        (self.other / "coconut_gemma.py").write_text('raise RuntimeError("must never import")')
        (self.other / "model.safetensors").touch()
        self.assertEqual(self.call({"action": "add", "path": str(self.other)})[0], 200)
        item = next(m for m in self.engine.library.values() if m.path == self.other)
        self.assertFalse(item.available)
        self.assertIn("custom code", item.reason)
        with self.assertRaisesRegex(ValueError, "custom code"):
            self.engine.select(item)

    def test_packing_endpoint_only_accepts_known_model_ids_from_local_clients(self):
        endpoint = "/api/littlebit"
        self.assertEqual(self.call(endpoint=endpoint), (200, {"status": "idle"}))
        self.assertEqual(self.call({"action": "cancel"}, "https://other.example", endpoint)[0], 403)
        for payload in (
            {"model": str(self.other / "model.gguf")},
            {"action": "choose"},
            {"model": []},
            {"model": "gguf/model.gguf"},
        ):
            self.assertEqual(self.call(payload, endpoint=endpoint)[0], 400, payload)
        self.assertEqual(self.call({"action": "cancel"}, endpoint=endpoint), (200, {"status": "idle"}))
        self.assertFalse((self.store / "LittleBit").exists())

    def test_variant_endpoint_is_local_and_preview_is_read_only(self):
        endpoint = "/api/variants"
        checkpoint = self.other / "base"
        checkpoint.mkdir()
        (checkpoint / "model.safetensors").touch()
        (checkpoint / "config.json").write_text('{"model_type":"llama"}')
        self.call({"action": "add", "path": str(self.other)})
        source = next(m for m in self.engine.library.values() if m.path == checkpoint)
        payload = dict(model=source.id, features=["coconut", "loop"])
        self.assertEqual(self.call(payload, "https://other.example", endpoint)[0], 403)
        for bad in ([], None, ["bad"], "loop", [{}]):
            self.assertEqual(self.call(dict(payload, features=bad), endpoint=endpoint)[0], 400)
        self.assertEqual(self.call(dict(payload, model=str(checkpoint)), endpoint=endpoint)[0], 400)
        code, preview = self.call(dict(payload, action="preview"), endpoint=endpoint)
        self.assertEqual((code, preview["added"]), (200, ["loop", "coconut"]))
        self.assertFalse((self.store / ".lmengine-variants").exists())
        code, result = self.call(payload, endpoint=endpoint)
        self.assertEqual((code, result["status"]), (200, "done"))
        saved = self.engine.library[result["output"]]
        self.assertEqual(saved.name, "base-loop-coconut")
        self.assertEqual(self.call(dict(payload, model=saved.id), endpoint=endpoint)[1]["already"], ["loop","coconut"])
        self.assertEqual(sorted(f.name for f in checkpoint.iterdir()), ["config.json", "model.safetensors"])
        self.call({"action": "remove", "path": str(self.other)})
        self.assertNotIn(saved.id, self.engine.library)
