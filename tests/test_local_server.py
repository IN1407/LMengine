"""Exercise the keyless listener and explicit model lifecycle over real HTTP."""
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from littlebit_runtime import web
from littlebit_runtime.local_server import LocalServer, ServerError


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Upstream(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.payload = body
        self.send_response(200)
        self.end_headers()
        if body.get("stream"):
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n')
        else:
            self.wfile.write(b'{"choices":[{"message":{"role":"assistant","content":"hello"}}]}')

    def log_message(self, *_):
        pass


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.owner = web.Engine(Path(self.temp.name), "cpu", 256)
        self.model = web.Model("gguf/test.gguf", "Test", "cpu", Path(self.temp.name) / "test.gguf")
        self.owner.library = {self.model.id: self.model}
        self.service = LocalServer(self.owner)
        self.addCleanup(self.service.stop)
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        self.upstream_thread = threading.Thread(target=self.upstream.serve_forever, daemon=True)
        self.upstream_thread.start()
        self.addCleanup(self.upstream.server_close)
        self.addCleanup(self.upstream_thread.join)
        self.addCleanup(self.upstream.shutdown)
        self.load_gate = threading.Event()
        self.load_gate.set()
        parent = self

        class FakeWorker:
            def __init__(self, model, ctx, use_ssd=False, ram_budget_gb=None):
                self.model, self.use_ssd, self.ram_budget_gb = model, use_ssd, ram_budget_gb
                self.model_bytes, self.state = 64, "loading"
                self.process = self
                self.pid = 99999999
                self.port = parent.upstream.server_port
                self.stopped = False

            def poll(self):
                return 0 if self.stopped else None

            def ready(self, cancelled=None):
                while not parent.load_gate.wait(.01):
                    if cancelled() or self.stopped:
                        raise ValueError("Cancelled")
                if cancelled():
                    raise ValueError("Cancelled")
                self.state = "ready"

            def stop(self):
                self.stopped = True

        self.patch = patch.object(web, "Worker", FakeWorker)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def request(self, method, path, data=None, headers=None, port=None):
        conn = HTTPConnection("127.0.0.1", port or self.service.port, timeout=5)
        try:
            conn.request(method, path, json.dumps(data) if data is not None else None,
                         {"Content-Type": "application/json", **(headers or {})})
            response = conn.getresponse()
            raw = response.read()
            return response.status, json.loads(raw) if response.getheader("Content-Type", "").startswith("application/json") else raw
        finally:
            conn.close()

    def start_loaded(self):
        self.service.start(free_port())
        self.service.load(self.model.id)
        self.wait_for("ready")

    def wait_for(self, state):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if self.service.status()["model_status"] == state:
                return
            time.sleep(.01)
        self.fail(f"Model did not reach {state}")

    def test_start_empty_without_auth_and_stop_releases_port(self):
        self.service.start(free_port())
        self.assertEqual(self.request("GET", "/health")[0], 200)
        self.assertEqual(self.request("GET", "/v1/models"), (200, {"object": "list", "data": []}))
        self.assertEqual(self.request("POST", "/v1/chat/completions", {"messages": []})[0], 503)
        port = self.service.port
        self.service.stop()
        self.assertFalse(self.service.status()["running"])
        with self.assertRaises(OSError):
            self.request("GET", "/health", port=port)
        self.service.start(port)
        self.assertEqual(self.request("GET", "/health")[0], 200)

    def test_explicit_load_stream_and_unload_without_api_key(self):
        self.start_loaded()
        models = self.request("GET", "/v1/models")[1]["data"]
        self.assertEqual(models[0]["id"], self.model.id)
        body = {"model": self.model.id, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
        status, data = self.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200)
        self.assertEqual(data["choices"][0]["message"]["content"], "hello")
        self.assertEqual(self.upstream.payload["max_tokens"], 8)
        body["stream"] = True
        self.assertIn(b"[DONE]", self.request("POST", "/v1/chat/completions", body)[1])
        self.assertIsNone(self.owner.worker, "API load must not replace the chat worker")
        self.service.unload()
        self.assertEqual(self.request("GET", "/v1/models")[1]["data"], [])
        self.assertEqual(self.request("POST", "/v1/chat/completions", body)[0], 503)

    def test_unknown_model_cannot_trigger_load_and_controls_are_private(self):
        self.start_loaded()
        body = {"model": "another-model", "messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(self.request("POST", "/v1/chat/completions", body)[0], 404)
        self.assertEqual(self.service.loaded_model(), self.model)
        for path in ("/", "/api/server", "/api/hub/downloads"):
            self.assertEqual(self.request("GET", path)[0], 404)
        self.assertEqual(self.request("POST", "/api/server/load", {})[0], 404)
        self.assertEqual(self.request("GET", "/v1/models", headers={"Origin": "https://evil.example"})[0], 403)

    def test_cancel_load_does_not_revive_worker_or_block_restart(self):
        self.load_gate.clear()
        self.service.start(free_port())
        self.service.load(self.model.id)
        with self.assertRaises(ServerError):
            self.service.load(self.model.id)
        self.service.unload()
        self.load_gate.set()
        self.assertIsNone(self.service.engine.worker)
        self.assertEqual(self.service.status()["model_status"], "unloaded")
        self.service.load(self.model.id)
        self.wait_for("ready")

    def test_invalid_port_conflict_and_model_validation(self):
        for port in (False, 0, -1, 65536, "1234"):
            with self.assertRaises(ServerError):
                self.service.start(port)
        with self.assertRaises(ServerError):
            self.service.start(self.upstream.server_port)
        self.assertFalse(self.service.status()["running"])
        with self.assertRaises(ServerError):
            self.service.load(self.model.id)
        self.service.start(free_port())
        with self.assertRaises(ServerError):
            self.service.load("missing")
        with self.assertRaises(ServerError):
            self.service.load(self.model.id, use_ssd=True)

    def test_gateway_controls_and_shutdown(self):
        self.owner.local_api = self.service
        with ThreadingHTTPServer(("127.0.0.1", 0), web.Handler) as gateway:
            gateway.engine = self.owner
            thread = threading.Thread(target=gateway.serve_forever, daemon=True)
            thread.start()
            try:
                port = free_port()
                self.assertEqual(self.request("POST", "/api/server/start", {"port": port}, port=gateway.server_port)[0], 200)
                self.assertEqual(self.request("POST", "/api/server/load", {"model": self.model.id}, port=gateway.server_port)[0], 202)
                self.wait_for("ready")
                self.assertTrue(self.request("GET", "/api/server", port=gateway.server_port)[1]["running"])
                self.assertEqual(self.request("POST", "/api/server/stop", {}, {"Origin": "https://evil.example"}, gateway.server_port)[0], 403)
                self.owner.shutdown()
                self.assertFalse(self.service.status()["running"])
            finally:
                gateway.shutdown()
                thread.join()
