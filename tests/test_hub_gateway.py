"""Exercise the Hub HTTP boundary without network access or model weights."""

from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock

from littlebit_runtime.hub import HubError
from littlebit_runtime import web


class HubGatewayTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        engine = web.Engine(Path(temp.name), "cpu", 256)
        self.hub = engine.hub = MagicMock()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
        self.server.engine = engine
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, headers=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            payload = json.dumps(body) if body is not None else None
            conn.request(method, path, payload, {"Content-Type": "application/json", **(headers or {})})
            response = conn.getresponse()
            data = response.read()
            if "application/json" in response.getheader("Content-Type", ""):
                data = json.loads(data)
            return response.status, data, response.getheader("Content-Type", "")
        finally:
            conn.close()

    def test_search_repository_and_jobs_are_exposed(self):
        self.hub.search.return_value = {"models": [{"id": "shibatch/tiny1m"}]}
        self.hub.repository.return_value = {"repo_id": "shibatch/tiny1m", "revision": "a" * 40,
                                            "variants": [{"id": "gguf:tiny1m.Q4_0.gguf"}]}
        self.hub.jobs.return_value = [{"id": "job", "status": "downloading"}]

        status, data, _ = self.request("GET", "/api/hub/search?q=tiny&format=gguf")
        self.assertEqual(status, 200)
        self.assertEqual(data["models"][0]["id"], "shibatch/tiny1m")
        self.hub.search.assert_called_once()
        status, data, _ = self.request("GET", "/api/hub/repository?repo_id=shibatch%2Ftiny1m&revision=" + "a" * 40)
        self.assertEqual(status, 200)
        self.assertEqual(data["variants"][0]["id"], "gguf:tiny1m.Q4_0.gguf")
        self.hub.repository.assert_called_once()
        status, data, _ = self.request("GET", "/api/hub/downloads")
        self.assertEqual(status, 200)
        self.assertEqual(data["jobs"][0]["id"], "job")

    def test_download_and_cancel_forward_selected_variant(self):
        self.hub.start.return_value = {"id": "job", "status": "queued"}
        self.hub.cancel.return_value = True
        body = {"repo_id": "shibatch/tiny1m", "revision": "a" * 40,
                "variant_ids": ["gguf:tiny1m.Q4_0.gguf"]}
        status, data, _ = self.request("POST", "/api/hub/download", body)
        self.assertEqual(status, 202)
        self.assertEqual(data["job"]["id"], "job")
        self.hub.start.assert_called_once_with(body["repo_id"], body["revision"], body["variant_ids"])
        status, _, _ = self.request("POST", "/api/hub/cancel", {"job_id": "job"})
        self.assertIn(status, (200, 202))
        self.hub.cancel.assert_called_once_with("job")

    def test_completed_download_refreshes_model_library(self):
        engine = self.server.engine
        self.assertEqual(engine.status()["models"], [])
        model = engine.directory / "hf" / "shibatch" / "tiny1m" / "tiny1m.Q4_0.gguf"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"GGUF")
        engine.refresh_library(model.parent)
        ids = {entry["id"] for entry in engine.status()["models"]}
        self.assertEqual(ids, {"gguf/hf/shibatch/tiny1m/tiny1m.Q4_0.gguf"})

    def test_hub_routes_keep_same_origin_guard(self):
        for method, path, body in (("GET", "/api/hub/downloads", None),
                                   ("POST", "/api/hub/download", {"repo_id": "shibatch/tiny1m"})):
            status, _, _ = self.request(method, path, body, {"Origin": "https://other.example"})
            self.assertEqual(status, 403)
        self.hub.jobs.assert_not_called()
        self.hub.start.assert_not_called()

    def test_hub_errors_are_structured_without_exposing_internal_details(self):
        self.hub.start.side_effect = HubError("This model variant is already downloading", 409)
        status, data, _ = self.request("POST", "/api/hub/download", {
            "repo_id": "shibatch/tiny1m", "revision": "a" * 40,
            "variant_ids": ["gguf:tiny1m.Q4_0.gguf"],
        })
        self.assertEqual(status, 409)
        self.assertIn("already downloading", data["error"]["message"])

        self.hub.repository.side_effect = RuntimeError("HF_TOKEN=secret")
        status, data, _ = self.request("GET", "/api/hub/repository?repo_id=shibatch%2Ftiny1m")
        self.assertEqual(status, 502)
        self.assertNotIn("secret", json.dumps(data))

        status, data, _ = self.request("POST", "/api/hub/download", {"repo_id": "bad", "variant_ids": float("nan")})
        self.assertEqual(status, 400)
        self.assertIn("error", data)

    def test_hub_assets_are_served(self):
        for path, mime in (("/hub.js", "text/javascript"), ("/hub.css", "text/css")):
            status, data, content_type = self.request("GET", path)
            self.assertEqual(status, 200)
            self.assertIn(mime, content_type)
            self.assertTrue(data)


if __name__ == "__main__":
    unittest.main()
