"""Exercise the keyless listener and explicit model lifecycle over real HTTP."""
from concurrent.futures import ThreadPoolExecutor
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
        if self.path in ("/apply-template", "/tokenize"):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"prompt":"hello","tokens":[1]}')
            return
        self.server.payload = body
        prompt = body["messages"][-1]["content"]
        self.server.arrivals.append((body["model"], prompt))
        if prompt in self.server.gates:
            self.server.gates[prompt].wait(5)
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
        self.second = web.Model("gguf/other.gguf", "Other", "cpu", Path(self.temp.name) / "other.gguf")
        self.owner.library = {m.id: m for m in (self.model, self.second)}
        self.service = LocalServer(self.owner)
        self.addCleanup(self.service.stop)
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        self.upstream.arrivals = []
        self.upstream.gates = {}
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
                self.ctx = ctx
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

    def wait_until(self, condition):
        deadline = time.monotonic() + 3
        while not condition():
            if time.monotonic() >= deadline:
                self.fail(f"Unexpected scheduler state: {self.owner.scheduler.status()}")
            time.sleep(.01)

    def complete(self, model, prompt, port=None, **params):
        return self.request("POST", "/v1/chat/completions", {
            "model": model.id, "messages": [{"role": "user", "content": prompt}], **params,
        }, port=port)

    def test_two_models_route_independently_and_unload_by_id(self):
        self.start_loaded()
        self.assertEqual(self.service.status()["scheduler"]["mode"], "single")
        first = self.service.engine.worker
        self.load_gate.clear()
        self.service.load(self.second.id, params={"context_length": 512, "temperature": 0.1})
        self.assertEqual(self.complete(self.second, "loading")[0], 503)
        self.assertEqual(self.complete(self.model, "available")[0], 200)
        self.assertEqual(self.service.loaded_models(), [self.model])
        self.load_gate.set()
        self.wait_for("ready")
        self.assertEqual([m["id"] for m in self.request("GET", "/v1/models")[1]["data"]],
                         [self.model.id, self.second.id])
        self.assertEqual(self.request("GET", "/health")[1]["scheduler"]["mode"], "multi")
        self.assertEqual([w["active_ctx"] for w in self.service.status()["workers"]], [256, 512])
        self.assertEqual(self.request("POST", "/v1/chat/completions", {"messages": []})[0], 400)
        self.assertEqual(self.complete(self.second, "other", stream=True)[0], 200)
        self.assertEqual(self.upstream.payload["model"], self.second.id)
        self.assertEqual(self.upstream.payload["temperature"], 0.1)
        self.assertEqual(self.complete(self.model, "first")[0], 200)
        self.assertNotIn("temperature", self.upstream.payload)
        self.owner.library["third"] = web.Model("third", "Third", "cpu", Path("third"))
        with self.assertRaises(ServerError):
            self.service.load("third", params={"temperature": 0.8})
        self.assertEqual(self.owner.settings.get_model_params("server", "third"), {})
        self.service.unload(self.second.id)
        self.assertFalse(first.stopped)
        self.assertEqual(self.complete(self.second, "missing")[0], 404)
        self.assertEqual(self.service.status()["scheduler"]["mode"], "single")
        self.assertEqual(self.request("POST", "/v1/chat/completions",
                                      {"messages": [{"role": "user", "content": "default"}]})[0], 200)

    def test_busy_worker_queues_in_order_without_blocking_other_model(self):
        self.start_loaded()
        self.service.load(self.second.id)
        self.wait_for("ready")
        self.owner.scheduler.max_waiting = 2
        gate = self.upstream.gates["first"] = threading.Event()
        with ThreadPoolExecutor(3) as pool:
            try:
                first = pool.submit(self.complete, self.model, "first", stream=True)
                self.wait_until(lambda: self.upstream.arrivals)
                second = pool.submit(self.complete, self.model, "second")
                self.wait_until(lambda: len(self.owner.scheduler.status()["waiting"]) == 1)
                third = pool.submit(self.complete, self.model, "third")
                self.wait_until(lambda: len(self.owner.scheduler.status()["waiting"]) == 2)
                self.assertEqual(self.complete(self.model, "excess")[0], 429)
                self.assertEqual(self.complete(self.second, "independent")[0], 200)
                with self.assertRaises(ServerError):
                    self.service.load(self.model.id)
                self.assertFalse(first.done())
            finally:
                gate.set()
            self.assertIn(b"[DONE]", first.result()[1])
            self.assertEqual([second.result()[0], third.result()[0]], [200, 200])
        self.assertEqual([p for _, p in self.upstream.arrivals], ["first", "independent", "second", "third"])

    def test_native_batch_admission_requires_multi_mode_and_context_space(self):
        self.start_loaded()
        self.service.engine.worker.parallel = 2
        self.owner.scheduler.max_waiting = 0
        bounds = dict(max_input_tokens=64, max_tokens=64)
        gate = self.upstream.gates["long"] = threading.Event()
        with ThreadPoolExecutor(1) as pool:
            try:
                first = pool.submit(self.complete, self.model, "long", **bounds)
                self.wait_until(lambda: self.upstream.arrivals)
                self.assertEqual(self.complete(self.model, "single", **bounds)[0], 429)
                self.service.load(self.second.id)
                self.wait_for("ready")
                self.assertEqual(self.complete(self.model, "unknown")[0], 429)
                self.assertEqual(self.complete(self.model, "too big", max_input_tokens=65, max_tokens=64)[0], 429)
                self.assertEqual(self.complete(self.model, "fits", **bounds)[0], 200)
                self.assertFalse(first.done())
                self.service.unload(self.second.id)
                self.assertEqual(self.complete(self.model, "back to single", **bounds)[0], 429)
            finally:
                gate.set()
            self.assertEqual(first.result()[0], 200)

    def test_failed_worker_is_isolated_and_can_be_reloaded(self):
        self.start_loaded()
        original = self.service.loaded_worker()
        self.service.load(self.second.id)
        self.wait_for("ready")
        self.service.loaded_worker(self.second.id).stop()
        self.assertEqual(self.service.loaded_models(), [self.model])
        self.assertEqual(self.service.status()["workers"][1]["model_status"], "error")
        self.assertEqual(self.service.health()["scheduler"]["mode"], "single")
        self.assertEqual(self.complete(self.second, "dead")[0], 503)
        self.assertEqual(self.complete(self.model, "alive")[0], 200)
        self.service.load(self.second.id)
        self.wait_for("ready")
        self.assertEqual(self.complete(self.second, "restarted")[0], 200)
        self.assertIs(self.service.loaded_worker(self.model.id), original)

    def test_chat_and_api_share_active_worker_limit(self):
        self.start_loaded()
        self.service.load(self.second.id)
        self.wait_for("ready")
        with self.owner.scheduler.schedule("chat-only", lambda: False):
            gate = self.upstream.gates["busy"] = threading.Event()
            with ThreadPoolExecutor(2) as pool:
                try:
                    first = pool.submit(self.complete, self.model, "busy")
                    self.wait_until(lambda: self.upstream.arrivals)
                    pending = pool.submit(self.complete, self.second, "waiting")
                    self.wait_until(lambda: self.owner.scheduler.status()["waiting"])
                    health = self.request("GET", "/health")[1]["scheduler"]
                    self.assertEqual(health, {"mode": "multi", "running": 2, "waiting": 1})
                    self.assertFalse(pending.done())
                finally:
                    gate.set()
                self.assertEqual(first.result()[0], 200)
                self.assertEqual(pending.result()[0], 200)

    def test_unload_invalidates_queued_requests_and_disconnect_frees_space(self):
        self.start_loaded()
        self.service.load(self.second.id)
        self.wait_for("ready")
        gate = self.upstream.gates["active"] = threading.Event()
        with ThreadPoolExecutor(3) as pool:
            try:
                active = pool.submit(self.complete, self.model, "active")
                self.wait_until(lambda: self.upstream.arrivals)
                conn = HTTPConnection("127.0.0.1", self.service.port, timeout=5)
                conn.request("POST", "/v1/chat/completions", json.dumps({
                    "model": self.model.id, "messages": [{"role": "user", "content": "abandoned"}]}))
                self.wait_until(lambda: self.owner.scheduler.status()["waiting"])
                conn.close()
                self.wait_until(lambda: not self.owner.scheduler.status()["waiting"])
                pending = pool.submit(self.complete, self.model, "pending")
                self.wait_until(lambda: self.owner.scheduler.status()["waiting"])
                unload = pool.submit(self.service.unload, self.model.id)
                self.assertEqual(pending.result(timeout=2)[0], 503)
                self.assertEqual(self.complete(self.second, "still ready")[0], 200)
            finally:
                gate.set()
            active.result()
            unload.result()
        self.assertEqual([p for _, p in self.upstream.arrivals], ["active", "still ready"])

    def test_overlapping_web_chats_borrow_and_release_second_worker(self):
        gate = self.upstream.gates["chat"] = threading.Event()
        with ThreadingHTTPServer(("127.0.0.1", 0), web.Handler) as gateway, ThreadPoolExecutor(2) as pool:
            gateway.engine = self.owner
            thread = threading.Thread(target=gateway.serve_forever, daemon=True)
            thread.start()
            try:
                first = pool.submit(self.complete, self.model, "chat", gateway.server_port)
                self.wait_until(lambda: self.upstream.arrivals)
                primary = self.owner.worker
                other_gate = self.upstream.gates["other"] = threading.Event()
                second = pool.submit(self.complete, self.second, "other", gateway.server_port)
                self.wait_until(lambda: len(self.upstream.arrivals) == 2)
                state = self.request("GET", "/api/models", port=gateway.server_port)[1]
                self.assertEqual(state["scheduler"]["mode"], "multi")
                self.assertEqual([w["active"] for w in state["workers"]], [self.model.id, self.second.id])
                temporary = self.owner.scheduler.chat[1].worker
                other_gate.set()
                self.assertEqual(second.result()[0], 200)
                self.wait_until(lambda: temporary.stopped)
                self.assertFalse(primary.stopped)
                self.assertEqual(self.owner.status()["scheduler"]["mode"], "single")
                gate.set()
                self.assertEqual(first.result()[0], 200)
            finally:
                for event in self.upstream.gates.values():
                    event.set()
                gateway.shutdown()
                thread.join()
                self.owner.shutdown()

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
                self.assertEqual(self.request("POST", "/api/server/load", {"model": self.second.id},
                                              port=gateway.server_port)[0], 202)
                self.wait_for("ready")
                self.assertEqual(self.request("POST", "/api/server/unload", {"model": None},
                                              port=gateway.server_port)[0], 400)
                self.assertEqual(self.request("POST", "/api/server/unload", {"model": self.model.id},
                                              port=gateway.server_port)[0], 200)
                self.assertEqual(self.service.loaded_models(), [self.second])
                self.assertEqual(self.request("POST", "/api/server/stop", {}, {"Origin": "https://evil.example"}, gateway.server_port)[0], 403)
                self.owner.shutdown()
                self.assertFalse(self.service.status()["running"])
            finally:
                gateway.shutdown()
                thread.join()
