"""Exercise the local chat HTTP interface without a model download or GPU."""
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import base64
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from littlebit_runtime import web


class WebTest(unittest.TestCase):
    def test_document_attachment_extraction(self):
        from littlebit_runtime.attachments import extract
        self.assertEqual(extract({"name": "notes.txt", "data": base64.b64encode(b"hello").decode()}), {"text": "hello"})
        with self.assertRaisesRegex(ValueError, "binary"):
            extract({"name": "data.bin", "data": base64.b64encode(b"\x00abc").decode()})
        with self.assertRaises(ValueError):
            extract({"name": "notes.txt", "data": "%%%!"})

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def test_discovery(self):
        for name in ("base.gguf", "sub/m-00001-of-00002.gguf", "sub/m-00002-of-00002.gguf",
                     ".partial/unready.gguf", "mmproj-image.gguf"):
            path = self.directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        checkpoint = self.directory / "my-mlx"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text('{"quant_mod":"LittleBitLinear"}')
        (checkpoint / "model.safetensors").touch()
        with patch.object(web.platform, "system", return_value="Darwin"), \
             patch.object(web.platform, "machine", return_value="arm64"), \
             patch.object(web.importlib.util, "find_spec", return_value=object()):
            library = web.discover(self.directory, "metal")
        self.assertEqual(set(library), {"gguf/base.gguf", "gguf/sub/m-00001-of-00002.gguf", "mlx/my-mlx"})

    def test_managed_mlx_shards_are_discovered_with_repository_name(self):
        path = self.directory / "hf" / "managed-model"
        path.mkdir(parents=True)
        (path / "config.json").write_text('{"model_type":"llama"}')
        (path / "model-00001-of-00002.safetensors").touch()
        (path / "model-00002-of-00002.safetensors").touch()
        (path / ".lmengine-hub.json").write_text(json.dumps({
            "repo_id": "mlx-community/example", "format": "mlx", "quantization": "4bit"}))
        with patch.object(web.platform, "system", return_value="Darwin"), \
             patch.object(web.platform, "machine", return_value="arm64"), \
             patch.object(web.importlib.util, "find_spec", return_value=object()):
            library = web.discover(self.directory, "metal")
        self.assertEqual(list(library), ["mlx/hf/managed-model"])
        self.assertEqual(next(iter(library.values())).name, "mlx-community/example · 4bit")

    def test_one_slot_coconut_checkpoint_uses_its_custom_worker(self):
        path = self.directory / "MCPilot"
        path.mkdir()
        (path / "config.json").write_text('{"model_type":"gemma4"}')
        (path / "coconut_config.json").write_text('{"latent_steps":1,"requires_custom_inference":true}')
        (path / "coconut_gemma.py").touch()
        (path / "model.safetensors").touch()
        with patch.object(web.platform, "system", return_value="Darwin"), \
             patch.object(web.platform, "machine", return_value="arm64"):
            model = web.discover(self.directory, "metal")["coconut/MCPilot"]
        self.assertEqual(model.backend, "coconut-mps")
        with patch.object(web.subprocess, "Popen") as popen:
            popen.return_value.stdout = io.StringIO("")
            web.Worker(model, 4096)
        command = popen.call_args.args[0]
        self.assertIn("littlebit_runtime.coconut_server", command)
        self.assertEqual(command[command.index("--device") + 1], "mps")

    def test_worker_explicitly_selects_gpu_layers(self):
        for backend, layers in (("cpu", "0"), ("metal", "auto"), ("cuda", "auto")):
            binary = self.directory / "build" / backend / "bin" / "llama-server"
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.touch()
            model = web.Model("gguf/test.gguf", "Test", backend, self.directory / "test.gguf")
            with patch.object(web, "ROOT", self.directory), patch.object(web.subprocess, "Popen") as popen:
                popen.return_value.stdout = io.StringIO("")
                web.Worker(model, 256)
            command = popen.call_args.args[0]
            self.assertEqual(command[command.index("-ngl") + 1], layers)

    def test_shutdown_prevents_late_worker(self):
        engine = web.Engine(self.directory, "cpu", 256)
        model = web.Model("gguf/test.gguf", "Test", "cpu", self.directory / "test.gguf")
        engine.shutdown()
        with patch.object(web, "Worker") as worker:
            with self.assertRaisesRegex(ValueError, "stopping"):
                engine.select(model)
            worker.assert_not_called()

    def test_ssd_mode_and_budget_reload_worker(self):
        engine = web.Engine(self.directory, "metal", 256)
        model = web.Model("gguf/moe.gguf", "MoE", "metal", self.directory / "moe.gguf", {"eligibleMoE": True})
        def factory(model, ctx, use_ssd=False, ram_budget_gb=None):
            worker = MagicMock(model=model, use_ssd=use_ssd, ram_budget_gb=ram_budget_gb)
            worker.process.poll.return_value = None
            return worker
        with patch.object(web, "Worker", side_effect=factory) as workers:
            native = engine.select(model)
            ssd = engine.select(model, use_ssd=True, ram_budget_gb=8)
            self.assertIsNot(ssd, native)
            native.stop.assert_called_once()
            self.assertIs(engine.select(model, use_ssd=True, ram_budget_gb=8), ssd)
            reduced = engine.select(model, use_ssd=True, ram_budget_gb=4)
            self.assertIsNot(reduced, ssd)
            self.assertEqual(workers.call_count, 3)
            engine.shutdown()

    def test_ineligible_ssd_is_rejected_before_loading(self):
        engine = web.Engine(self.directory, "cpu", 256)
        model = web.Model("gguf/dense.gguf", "Dense", "cpu", self.directory / "dense.gguf", {"eligibleMoE": False})
        engine.library = {model.id: model}
        with ThreadingHTTPServer(("127.0.0.1", 0), web.Handler) as server:
            server.engine = engine
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.object(web, "Worker") as worker:
                    for value in (True, "yes"):
                        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                        conn.request("POST", "/v1/chat/completions", json.dumps({"model": model.id,
                            "messages": [{"role": "user", "content": "Hi"}], "use_ssd": value}))
                        response = conn.getresponse()
                        self.assertEqual(response.status, 400)
                        response.read()
                        conn.close()
                    worker.assert_not_called()
            finally:
                server.shutdown()
                thread.join()

    def test_ssd_memory_includes_native_descendants(self):
        with patch.object(web.subprocess, "check_output", return_value=b"10 1 100\n11 10 200\n12 11 300\n99 1 900\n"):
            self.assertEqual(web.resident_tree_bytes(10), 600 * 1024)

    def test_loader_progress_tracks_materialized_weights_only_until_ready(self):
        worker = web.Worker.__new__(web.Worker)
        worker.diagnostics = []
        worker.process = MagicMock(pid=1000, stdout=io.StringIO(
            "littlebit_loading=0/100\nlittlebit_loading=34/100\n"
            "littlebit_loading=101/100\nlittlebit_loading=0/0\n"))
        worker.process.poll.return_value = None
        worker.model = web.Model("mlx/test", "Test", "mlx", self.directory)
        worker.state, worker.model_bytes = "loading", None
        worker._read_logs()
        slot = web.WorkerSlot(256)
        slot.worker = worker
        with patch.object(web, "resident_bytes", return_value=123):
            self.assertEqual(slot.worker_status()["load_progress"], {"done": 34, "total": 100})
            worker.state, worker.model_bytes = "ready", 100
            self.assertIsNone(slot.worker_status()["load_progress"])

    def test_disconnect_during_model_load_stops_worker(self):
        engine = web.Engine(self.directory, "cpu", 256)
        model = web.Model("gguf/test.gguf", "Test", "cpu", self.directory / "test.gguf")
        engine.library = {model.id: model}
        started, cancelled_seen = threading.Event(), threading.Event()
        worker = MagicMock(model=model, use_ssd=False, ram_budget_gb=None)
        worker.process.poll.return_value = None
        def wait_ready(cancelled=None):
            started.set()
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                if cancelled():
                    cancelled_seen.set()
                    raise ValueError("Request cancelled while loading the model")
                time.sleep(.01)
            raise RuntimeError("Load did not observe disconnect")
        worker.ready.side_effect = wait_ready
        with ThreadingHTTPServer(("127.0.0.1", 0), web.Handler) as server:
            server.engine = engine
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.object(web, "Worker", return_value=worker):
                    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                    conn.request("POST", "/v1/chat/completions", json.dumps({"model": model.id,
                        "messages": [{"role": "user", "content": "Hi"}], "stream": True}))
                    self.assertTrue(started.wait(2))
                    conn.close()
                    self.assertTrue(cancelled_seen.wait(2))
                    deadline = time.monotonic() + 2
                    while engine.lock.locked() and time.monotonic() < deadline:
                        time.sleep(.01)
                    self.assertFalse(engine.lock.locked())
                    worker.stop.assert_called_once()
                    self.assertIsNone(engine.worker)
            finally:
                server.shutdown()
                thread.join()

    def test_disconnect_releases_stream(self):
        model = web.Model("gguf/test.gguf", "Test", "cpu", self.directory / "test.gguf")
        engine = web.Engine(self.directory, "cpu", 256)
        engine.library = {model.id: model}
        release = threading.Event()

        class SlowUpstream(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.flush()
                release.wait(5)

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), SlowUpstream) as upstream, \
             ThreadingHTTPServer(("127.0.0.1", 0), web.Handler) as gateway:
            gateway.engine = engine
            upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
            gateway_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
            upstream_thread.start()
            gateway_thread.start()
            worker = MagicMock(model=model, port=upstream.server_port, state="ready")
            worker.process.poll.return_value = None
            with patch.object(engine, "select", return_value=worker):
                client = HTTPConnection("127.0.0.1", gateway.server_port, timeout=5)
                try:
                    client.request("POST", "/v1/chat/completions", json.dumps({
                        "model": model.id, "messages": [{"role": "user", "content": "Hi"}], "stream": True,
                    }), {"Content-Type": "application/json"})
                    reply = client.getresponse()
                    self.assertEqual(reply.status, 200)
                    reply.close()
                finally:
                    client.close()
                deadline = time.monotonic() + 2
                while engine.lock.locked() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertFalse(engine.lock.locked(), "A disconnected stream held the generation lock")
            release.set()
            gateway.shutdown()
            upstream.shutdown()
            gateway_thread.join()
            upstream_thread.join()

    def test_model_switch_stream_and_errors(self):
        engine = web.Engine(self.directory, "cpu", 256)
        native = web.Model("gguf/little.gguf", "Little", "cpu", self.directory / "little.gguf")
        mlx = web.Model("mlx/little", "Little", "mlx", self.directory / "little")
        engine.library = {model.id: model for model in (native, mlx)}
        with ThreadingHTTPServer(("127.0.0.1", 0), web.Handler) as server:
            server.engine = engine
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                self.exercise_requests(server.server_port, engine, native, mlx)
            finally:
                server.shutdown()
                thread.join()

    def exercise_requests(self, port, engine, native, mlx):
        def request(body=None):
            conn = HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                if body is None:
                    conn.request("GET", "/api/models")
                else:
                    conn.request("POST", "/v1/chat/completions", json.dumps(body),
                                 {"Content-Type": "application/json"})
                res = conn.getresponse()
                data = res.read()
                if "application/json" in res.getheader("Content-Type", ""):
                    data = json.loads(data)
                return res.status, data
            finally:
                conn.close()

        def stub_worker(model, ctx, use_ssd=False, ram_budget_gb=None):
            worker = MagicMock(model=model, port=12345, state="ready",
                               model_bytes=256 if model.backend == "mlx" else 128,
                               use_ssd=use_ssd, ram_budget_gb=ram_budget_gb)
            worker.process.poll.return_value = None
            worker.process.pid = 1234
            return worker

        messages = [{"role": "user", "content": "My name is Lee."}]
        events = b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: [DONE]\n\n'
        with patch.object(web, "Worker", side_effect=stub_worker) as workers, \
             patch.object(web, "HTTPConnection") as upstream, \
             patch.object(web, "resident_bytes", return_value=4096):
            response = upstream.return_value.getresponse.return_value
            response.status = 200
            response.__iter__.return_value = events.splitlines(keepends=True)
            self.assertIsNone(request()[1]["model_bytes"])
            self.assertEqual(request({"model": native.id, "messages": messages, "stream": True}), (200, events))
            self.assertEqual(request()[1]["model_bytes"], 128)
            first = engine.worker

            messages.extend([{"role": "assistant", "content": "Hi"}, {"role": "user", "content": "My name?"}])
            self.assertEqual(request({"model": mlx.id, "messages": messages, "stream": True}), (200, events))
            sent = json.loads(upstream.return_value.request.call_args.args[2])
            self.assertEqual(sent["messages"], messages)
            self.assertEqual(sent["model"], str(mlx.path))
            first.stop.assert_called_once()
            status = request()[1]
            self.assertEqual((status["active"], status["model_bytes"], status["rss_bytes"]), (mlx.id, 256, 4096))
            engine.worker.model_bytes = None
            self.assertEqual(request()[1]["status"], "loading")
            engine.worker.model_bytes = 256
            self.assertEqual(request({"model": "unknown", "messages": messages})[0], 400)
            self.assertEqual(request({"model": mlx.id, "messages": []})[0], 400)
            for field in ({"stream": "true"}, {"stream_options": []}, {"max_tokens": 0},
                          {"top_p": 2}, {"temperature": True}):
                self.assertEqual(request({"model": mlx.id, "messages": messages, **field})[0], 400)

            response.__iter__.return_value = [b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n']
            status, truncated = request({"model": mlx.id, "messages": messages, "stream": True})
            self.assertEqual(status, 200)
            self.assertIn(b'"error": {"message": "The model stream ended before completion"}', truncated)
            response.__iter__.return_value = events.splitlines(keepends=True)

            response.status = 422
            response.read.return_value = b'{"error":{"message":"bad prompt"}}'
            self.assertEqual(request({"model": mlx.id, "messages": messages, "stream": True}),
                             (422, {"error": {"message": "bad prompt"}}))
            self.assertEqual(workers.call_count, 2)
            with engine.lock:
                self.assertEqual(request({"model": native.id, "messages": messages})[0], 409)
            engine.worker.process.poll.return_value = 1
            status = request()[1]
            self.assertEqual(status["status"], "error")
            self.assertIsNone(status["model_bytes"])
            self.assertIsNone(status["rss_bytes"])
