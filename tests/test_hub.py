"""Model choices and safe managed downloads use tiny, in-memory Hub fixtures."""
import json
import hashlib
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from littlebit_runtime.hub import HubError, HubService


SHA = "a" * 40


class FakeApi:
    def __init__(self, files):
        self.files = files
        self.search_kwargs = None

    def model_info(self, repo_id, *, revision=None, files_metadata=False):
        assert repo_id == "org/model"
        return SimpleNamespace(sha=SHA, gated=False, siblings=[
            SimpleNamespace(rfilename=name, size=len(data),
                            blob_id=hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest())
            for name, data in self.files.items()])

    def list_models(self, **kwargs):
        self.search_kwargs = kwargs
        return [SimpleNamespace(id="org/model", downloads=10, likes=2, tags=["gguf"], gated=False)]


class FakeResponse:
    status_code = 200

    def __init__(self, body, on_chunk=None, status=200):
        self.body = body
        self.on_chunk = on_chunk
        self.status_code = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        for part in (self.body[:1], self.body[1:]):
            if part:
                yield part
                if self.on_chunk:
                    self.on_chunk()


class FakeSession:
    def __init__(self, files, on_chunk=None):
        self.files = files
        self.on_chunk = on_chunk
        self.requests = []

    def get(self, url, *, headers, stream, timeout):
        self.requests.append((url, headers))
        name = url.split("/resolve/" + SHA + "/", 1)[1]
        body = self.files[name]
        start = int(headers["Range"].split("=")[1].split("-")[0]) if "Range" in headers else 0
        return FakeResponse(body[start:], self.on_chunk, 206 if start else 200)

    def close(self):
        pass


class HubTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.files = {"model-Q4_K_M-00001-of-00002.gguf": b"one",
                      "model-Q4_K_M-00002-of-00002.gguf": b"two",
                      "model-IQ1_S.gguf": b"tiny",
                      "4bit/config.json": b'{}', "4bit/model.safetensors": b"safe",
                      "8bit/config.json": b'{}', "8bit/model.safetensors": b"large"}
        self.api = FakeApi(self.files)
        self.session = FakeSession(self.files)
        self.paths = []
        self.service = HubService(self.root, on_complete=self.paths.append, api=self.api, session=self.session)
        self.addCleanup(self.service.close)

    def wait(self, job_id):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            job = next(job for job in self.service.jobs() if job["id"] == job_id)
            if job["status"] in ("completed", "cancelled", "error"):
                return job
            time.sleep(.01)
        self.fail("download did not settle")

    def test_catalog_separates_quantizations_and_complete_shards(self):
        result = self.service.repository("org/model")
        self.assertEqual(result["revision"], SHA)
        variants = {v["id"]: v for v in result["variants"]}
        self.assertEqual(len(variants["gguf:model-Q4_K_M"]["files"]), 2)
        self.assertEqual(variants["gguf:model-Q4_K_M"]["size"], 6)
        self.assertEqual(variants["gguf:model-IQ1_S.gguf"]["quantization"], "IQ1_S")
        self.assertEqual({f["name"] for f in variants["safetensors:4bit/model"]["files"]},
                         {"4bit/config.json", "4bit/model.safetensors"})
        self.assertEqual({f["name"] for f in variants["safetensors:8bit/model"]["files"]},
                         {"8bit/config.json", "8bit/model.safetensors"})
        self.assertIn("4-bit", variants["safetensors:4bit/model"]["label"])

    def test_incomplete_shards_are_not_downloadable(self):
        del self.files["model-Q4_K_M-00002-of-00002.gguf"]
        variant = next(v for v in self.service.repository("org/model")["variants"] if v["id"] == "gguf:model-Q4_K_M")
        self.assertFalse(variant["downloadable"])
        with self.assertRaises(HubError):
            self.service.start("org/model", SHA, variant["id"])

    def test_download_selected_variant_and_manifest(self):
        job = self.service.start("org/model", SHA, "gguf:model-Q4_K_M")
        done = self.wait(job["id"])
        self.assertEqual(done["status"], "completed", done["error"])
        self.assertEqual(done["downloaded_bytes"], 6)
        self.assertEqual(len(self.paths), 1)
        final = self.paths[0]
        self.assertEqual((final / "model-Q4_K_M-00001-of-00002.gguf").read_bytes(), b"one")
        self.assertEqual((final / "model-Q4_K_M-00002-of-00002.gguf").read_bytes(), b"two")
        self.assertFalse((final / "model-IQ1_S.gguf").exists())
        manifest = json.loads((final / ".lmengine-hub.json").read_text())
        self.assertEqual(manifest["variant_id"], "gguf:model-Q4_K_M")
        self.assertEqual(len(self.session.requests), 2)
        with self.assertRaisesRegex(HubError, "already installed"):
            self.service.start("org/model", SHA, "gguf:model-Q4_K_M")

    def test_cancel_keeps_partial_hidden_and_retry_resumes(self):
        first_chunk = threading.Event()
        release = threading.Event()
        def on_chunk():
            first_chunk.set()
            release.wait(2)
        self.session.on_chunk = on_chunk
        job = self.service.start("org/model", SHA, "gguf:model-IQ1_S.gguf")
        self.assertTrue(first_chunk.wait(2))
        self.assertTrue(self.service.cancel(job["id"]))
        release.set()
        self.assertEqual(self.wait(job["id"])["status"], "cancelled")
        self.assertEqual(self.paths, [])
        self.assertEqual(list(self.root.rglob("*.gguf"))[0].parts.count(".hf-downloads"), 1)
        self.session.on_chunk = None
        retry = self.service.start("org/model", SHA, "gguf:model-IQ1_S.gguf")
        self.assertEqual(self.wait(retry["id"])["status"], "completed")
        self.assertEqual(self.paths[0].joinpath("model-IQ1_S.gguf").read_bytes(), b"tiny")
        self.assertEqual(self.session.requests[-1][1]["Range"], "bytes=1-")

    def test_retry_skips_variants_already_published(self):
        first = self.service.start("org/model", SHA, "gguf:model-IQ1_S.gguf")
        self.assertEqual(self.wait(first["id"])["status"], "completed")
        retry = self.service.start("org/model", SHA, ["gguf:model-IQ1_S.gguf", "gguf:model-Q4_K_M"])
        self.assertEqual(self.wait(retry["id"])["status"], "completed")
        self.assertEqual(retry["variant_ids"], ["gguf:model-Q4_K_M"])
        self.assertEqual(len(self.paths), 2)

    def test_empty_file_download(self):
        self.files["empty.gguf"] = b""
        job = self.service.start("org/model", SHA, "gguf:empty.gguf")
        self.assertEqual(self.wait(job["id"])["status"], "completed")

    def test_duplicate_job_rejected_and_close_cancels(self):
        started = threading.Event()
        release = threading.Event()
        def on_chunk():
            started.set()
            release.wait(2)
        self.session.on_chunk = on_chunk
        job = self.service.start("org/model", SHA, "gguf:model-IQ1_S.gguf")
        self.assertTrue(started.wait(2))
        with self.assertRaisesRegex(HubError, "already downloading"):
            self.service.start("org/model", SHA, "gguf:model-IQ1_S.gguf")
        self.service.cancel(job["id"])
        release.set()
        self.assertEqual(self.wait(job["id"])["status"], "cancelled")

    def test_path_validation_and_disk_preflight(self):
        self.files["../escape.gguf"] = b"bad"
        self.files["sub/../../bad.gguf"] = b"bad"
        ids = {v["id"] for v in self.service.repository("org/model")["variants"]}
        self.assertNotIn("gguf:../escape.gguf", ids)
        self.assertNotIn("gguf:sub/../../bad.gguf", ids)
        with self.assertRaises(HubError):
            self.service.repository("../model")
        fake_usage = SimpleNamespace(free=1)
        with patch("littlebit_runtime.hub.shutil.disk_usage", return_value=fake_usage):
            job = self.service.start("org/model", SHA, "gguf:model-IQ1_S.gguf")
            self.assertEqual(self.wait(job["id"])["status"], "error")
            self.assertIn("Insufficient", self.service.jobs()[0]["error"])
        self.assertEqual(self.paths, [])

    def test_search_uses_format_filter(self):
        self.assertEqual(self.service.search("tiny", format="gguf")["models"][0]["id"], "org/model")
        self.assertEqual(self.api.search_kwargs["filter"], "gguf")
        self.assertEqual(self.service.search("")["models"][0]["id"], "org/model")
        self.assertNotIn("search", self.api.search_kwargs)
        self.assertEqual(self.service.search("https://huggingface.co/org/model")["models"][0]["id"], "org/model")

    def test_safetensors_variants_are_independent_and_flattened(self):
        self.files.update({"config.json": b'{"model_type":"gpt2"}',
                           "model-Q4.safetensors": b"q4", "model-IQ1.safetensors": b"iq1"})
        variants = {v["id"]: v for v in self.service.repository("org/model")["variants"]}
        self.assertIn("safetensors:model-Q4", variants)
        self.assertIn("safetensors:model-IQ1", variants)
        job = self.service.start("org/model", SHA, "safetensors:4bit/model")
        self.assertEqual(self.wait(job["id"])["status"], "completed")
        self.assertEqual(self.paths[0].joinpath("config.json").read_bytes(), b"{}")
        self.assertEqual(self.paths[0].joinpath("model.safetensors").read_bytes(), b"safe")
        self.assertFalse(self.paths[0].joinpath("4bit").exists())

    def test_checksum_detects_corrupt_download_and_redacts_network_error(self):
        name = "model-IQ1_S.gguf"
        original = self.files[name]
        self.api.model_info = lambda *args, **kwargs: SimpleNamespace(
            sha=SHA, gated=False, siblings=[SimpleNamespace(rfilename=name, size=len(original),
                                                              blob_id=hashlib.sha1(b"blob 4\0" + original).hexdigest())])
        self.session.files = {name: b"evil"}
        job = self.service.start("org/model", SHA, "gguf:model-IQ1_S.gguf")
        self.assertEqual(self.wait(job["id"])["status"], "error")
        self.assertIn("checksum mismatch", self.service.jobs()[0]["error"])
        self.assertEqual(self.paths, [])
        self.session.get = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("secret signed URL"))
        retry = self.service.start("org/model", SHA, "gguf:model-IQ1_S.gguf")
        self.assertEqual(self.wait(retry["id"])["error"], "Download failed; check the connection and retry")

    def test_symlink_storage_parent_rejected(self):
        (self.root / "hf").symlink_to(self.root / "outside")
        with self.assertRaisesRegex(HubError, "symlink"):
            self.service.start("org/model", SHA, "gguf:model-IQ1_S.gguf")


if __name__ == "__main__":
    unittest.main()
