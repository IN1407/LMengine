"""Tests for parameter schemas, persistence, presets, overflow policies, and per-model chat/server config."""

from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from littlebit_runtime import coconut_server, reference, web
from littlebit_runtime.parameters import (
    SettingsStore,
    native_context_length,
    translate_generation_payload,
    truncate_messages,
    validate_param_value,
    validate_params,
)


def _free_port():
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _write_minimal_gguf(path: Path, *, arch="llama", context_length=8192):
    """Write a minimal valid GGUF v3 header containing general.architecture and <arch>.context_length."""
    def gguf_str(text: str) -> bytes:
        raw = text.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, 2)  # version=3, tensor_count=0, kv_count=2
    buf += gguf_str("general.architecture") + struct.pack("<I", 8) + gguf_str(arch)
    buf += gguf_str(f"{arch}.context_length") + struct.pack("<II", 4, context_length)
    path.write_bytes(bytes(buf))


class ParameterUnitTests(unittest.TestCase):
    def test_validation_accepts_valid_lmstudio_params_and_rejects_bad_values(self):
        cleaned = validate_params({
            "context_length": 8192,
            "max_input_tokens": 2048,
            "overflow_policy": "truncate",
            "max_tokens": -1,
            "n_keep": -1,
            "gpu_layers": "all",
            "threads": 6,
            "batch_size": 1024,
            "ubatch_size": 256,
            "flash_attn": True,
            "kv_offload": False,
            "cache_type_k": "q8_0",
            "cache_type_v": "q4_0",
            "kv_bits": 4,
            "load_mode": "mmap+mlock",
            "rope_freq_base": 500000.0,
            "rope_freq_scale": 0.5,
            "ctx_shift": True,
            "temperature": 0.6,
            "top_p": 0.9,
            "top_k": 50,
            "min_p": 0.05,
            "typical_p": 0.95,
            "repeat_penalty": 1.1,
            "repeat_last_n": 128,
            "presence_penalty": 0.2,
            "frequency_penalty": -0.2,
            "dry_multiplier": 0.8,
            "dry_base": 1.75,
            "dry_allowed_length": 2,
            "dry_penalty_last_n": 64,
            "xtc_probability": 0.1,
            "xtc_threshold": 0.2,
            "mirostat": 2,
            "mirostat_tau": 5.0,
            "mirostat_eta": 0.1,
            "seed": -1,
            "stop": "<|end|>",
            "enable_thinking": False,
            "system_prompt": "Be concise.",
        })
        self.assertEqual(cleaned["gpu_layers"], "auto")
        self.assertEqual(cleaned["flash_attn"], "on")
        self.assertEqual(cleaned["stop"], ["<|end|>"])
        self.assertEqual(cleaned["max_tokens"], -1)

        bad_cases = [
            ("unknown_key", 1),
            ("context_length", 0),
            ("context_length", True),
            ("max_input_tokens", -1),
            ("overflow_policy", "middle-out"),
            ("max_tokens", 0),
            ("max_tokens", -2),
            ("max_tokens", True),
            ("top_p", 1.5),
            ("temperature", float("nan")),
            ("cache_type_k", "int2"),
            ("load_mode", "invalid"),
            ("gpu_layers", -1),
            ("mirostat", 3),
            ("presence_penalty", 5.0),
            ("seed", -2),
            ("dry_penalty_last_n", -1),
            ("ram_budget_gb", 1.5),
            ("ram_budget_gb", 2048.0),
            ("ram_budget_gb", float("nan")),
        ]
        for key, val in bad_cases:
            with self.subTest(key=key, val=val), self.assertRaises(ValueError):
                validate_param_value(key, val)

    def test_native_context_extraction_gguf_and_hf_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gguf_path = root / "model.gguf"
            _write_minimal_gguf(gguf_path, arch="qwen3", context_length=40960)
            self.assertEqual(native_context_length(gguf_path), 40960)

            hf_dir = root / "hf"
            hf_dir.mkdir()
            (hf_dir / "config.json").write_text(json.dumps({
                "model_type": "gemma3",
                "text_config": {"max_position_embeddings": 131072},
            }))
            self.assertEqual(native_context_length(hf_dir), 131072)

            sentinel_dir = root / "sentinel"
            sentinel_dir.mkdir()
            (sentinel_dir / "tokenizer_config.json").write_text(json.dumps({
                "model_max_length": 1000000000000000019884624838656,
            }))
            self.assertIsNone(native_context_length(sentinel_dir))

    def test_truncate_messages_preserves_system_and_latest_turn(self):
        msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "u1 " * 15},
            {"role": "assistant", "content": "a1 " * 15},
            {"role": "user", "content": "latest question"},
        ]
        def count(cand):
            return sum(len(m["content"].split()) + 3 for m in cand)

        kept, truncated, count_val = truncate_messages(msgs, count, 15)
        self.assertTrue(truncated)
        self.assertLessEqual(count_val, 15)
        self.assertEqual(kept[0], msgs[0])
        self.assertEqual(kept[-1], msgs[-1])

        with self.assertRaisesRegex(ValueError, "even after dropping earlier turns"):
            truncate_messages(msgs, count, 5)

    def test_truncate_messages_skips_orphan_assistant_turns_for_strict_templates(self):
        msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "old question " * 10},
            {"role": "assistant", "content": "short"},
            {"role": "user", "content": "latest"},
        ]

        def strict_alternating_count(cand):
            non_sys = [m for m in cand if m["role"] not in ("system", "developer")]
            for idx, msg in enumerate(non_sys):
                expected_role = "user" if idx % 2 == 0 else "assistant"
                if msg["role"] != expected_role:
                    raise ValueError(f"Conversation roles must alternate user/assistant (got {msg['role']} at {idx})")
            return sum(len(m["content"].split()) + 3 for m in cand)

        kept, truncated, count_val = truncate_messages(msgs, strict_alternating_count, 20)
        self.assertTrue(truncated)
        self.assertLessEqual(count_val, 20)
        self.assertEqual(kept, [msgs[0], msgs[-1]])

    def test_settings_store_persistence_isolation_and_presets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SettingsStore(root)
            store.set_model_params("chat", "gguf/a.gguf", {"temperature": 0.3, "context_length": 2048})
            store.set_model_params("server", "gguf/a.gguf", {"temperature": 0.1, "system_prompt": "API sys"})
            preset = store.save_preset("Deterministic", {"temperature": 0.0, "top_p": 1.0, "seed": 42})
            self.assertEqual(preset["id"], "deterministic")

            reloaded = SettingsStore(root)
            self.assertEqual(reloaded.get_model_params("chat", "gguf/a.gguf")["temperature"], 0.3)
            self.assertEqual(reloaded.get_model_params("server", "gguf/a.gguf")["system_prompt"], "API sys")

            applied = reloaded.apply_preset("deterministic", "chat", "gguf/b.gguf")
            self.assertEqual(applied, {"temperature": 0.0, "top_p": 1.0, "seed": 42})
            reloaded.reset_model_params("chat", "gguf/b.gguf")
            self.assertEqual(reloaded.get_model_params("chat", "gguf/b.gguf"), {})
            reloaded.delete_preset("deterministic")
            self.assertEqual(reloaded.snapshot()["presets"], {})
            # Dot-prefixed settings file must not interfere with model discovery.
            self.assertEqual(web.discover(root, "cpu"), {})

    def test_translate_generation_payload_for_mlx_and_gguf(self):
        params = {
            "max_tokens": -1,
            "seed": -1,
            "repeat_penalty": 1.0,
            "repeat_last_n": 0,
            "xtc_probability": 0.2,
            "xtc_threshold": 0.1,
            "enable_thinking": False,
        }
        mlx_out = translate_generation_payload(params, backend="mlx", context_length=4096, prompt_tokens=100)
        self.assertEqual(mlx_out["max_tokens"], 3996)
        self.assertNotIn("seed", mlx_out)
        self.assertNotIn("repetition_penalty", mlx_out)
        self.assertIs(type(mlx_out["xtc_probability"]), float)
        self.assertEqual(mlx_out["chat_template_kwargs"], {"enable_thinking": False})

        gguf_out = translate_generation_payload(params, backend="gguf", context_length=4096)
        self.assertEqual(gguf_out["max_tokens"], -1)
        self.assertEqual(gguf_out["seed"], -1)
        self.assertEqual(gguf_out["chat_template_kwargs"], {"enable_thinking": False})

        gguf_last_n = translate_generation_payload(
            {"repeat_last_n": -1, "dry_penalty_last_n": 64}, backend="gguf", context_length=2048
        )
        self.assertEqual(gguf_last_n["repeat_last_n"], 2048)
        self.assertEqual(gguf_last_n["dry_penalty_last_n"], 64)


class WorkerCommandAndReloadTests(unittest.TestCase):
    def test_worker_builds_gguf_and_mlx_load_flags_and_engine_reloads_on_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gguf_path = root / "tiny.gguf"
            _write_minimal_gguf(gguf_path, context_length=2048)
            model = web.Model("gguf/tiny.gguf", "Tiny", "metal", gguf_path, native_context=2048)
            mlx_dir = root / "mlx_tiny"
            mlx_dir.mkdir()
            mlx_model = web.Model("mlx/mlx_tiny", "MLX Tiny", "mlx", mlx_dir, native_context=4096)

            commands = []
            class FakeProc:
                def __init__(self, cmd):
                    self.cmd = cmd
                    self.stdout = io.StringIO("")
                    self.pid = 12345
                    self.stopped = False
                def poll(self):
                    return 0 if self.stopped else None
                def terminate(self):
                    self.stopped = True
                def wait(self, timeout=None):
                    return 0

            def fake_popen(cmd, **kwargs):
                commands.append(cmd)
                return FakeProc(cmd)

            engine = web.Engine(root, "metal", 4096)
            engine.library = {model.id: model, mlx_model.id: mlx_model}

            with patch.object(web.subprocess, "Popen", side_effect=fake_popen), \
                 patch("littlebit_runtime.cli.native_binary", return_value=Path("/usr/bin/true")), \
                 patch.object(web.Worker, "ready"):
                w1 = engine.select(model, load_options={
                    "context_length": 1024, "gpu_layers": 16, "threads": 4,
                    "batch_size": 512, "ubatch_size": 128, "flash_attn": "on",
                    "kv_offload": False, "cache_type_k": "q8_0", "cache_type_v": "q4_0",
                    "load_mode": "mlock", "rope_freq_base": 50000.0, "rope_freq_scale": 0.5,
                    "ctx_shift": False,
                })
                cmd1 = commands[-1]
                self.assertEqual(cmd1[cmd1.index("--parallel") + 1], "2")
                self.assertIn("--kv-unified", cmd1)
                self.assertIn("--cont-batching", cmd1)
                for flag in ("-c", "1024", "-ngl", "16", "-t", "4", "-b", "512", "-ub", "128",
                             "-fa", "on", "-nkvo", "-ctk", "q8_0", "-ctv", "q4_0", "-lm", "mlock",
                             "--rope-freq-base", "50000.0", "--rope-freq-scale", "0.5", "--no-context-shift"):
                    self.assertIn(flag, cmd1)
                # Identical options reuse worker.
                w1_again = engine.select(model, load_options={
                    "context_length": 1024, "gpu_layers": 16, "threads": 4,
                    "batch_size": 512, "ubatch_size": 128, "flash_attn": "on",
                    "kv_offload": False, "cache_type_k": "q8_0", "cache_type_v": "q4_0",
                    "load_mode": "mlock", "rope_freq_base": 50000.0, "rope_freq_scale": 0.5,
                    "ctx_shift": False,
                })
                self.assertIs(w1_again, w1)
                self.assertEqual(len(commands), 1)
                # Changing threads reloads worker.
                w2 = engine.select(model, load_options={"context_length": 1024, "threads": 8})
                self.assertIsNot(w2, w1)
                self.assertEqual(len(commands), 2)
                # MLX options produce --ctx-size, --prefill-step-size, --kv-bits.
                engine.select(mlx_model, load_options={"context_length": 2048, "ubatch_size": 512, "kv_bits": 4})
                mlx_cmd = commands[-1]
                for flag in ("--ctx-size", "2048", "--prefill-step-size", "512", "--kv-bits", "4"):
                    self.assertIn(flag, mlx_cmd)
                engine.shutdown()


class GatewayAndServerParamsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        gguf_path = self.root / "demo.gguf"
        _write_minimal_gguf(gguf_path, context_length=8192)
        self.engine = web.Engine(self.root, "cpu")
        self.model = self.engine.library["gguf/demo.gguf"]
        self.upstream_requests = []
        parent = self

        class StubUpstream(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                parent.upstream_requests.append((self.path, body))
                if self.path == "/apply-template":
                    text = "|".join(f"{m['role']}:{m['content']}" for m in body["messages"])
                    data = {"prompt": text}
                elif self.path == "/tokenize":
                    # Deterministic token count: 1 token per word + 2 per turn
                    tokens = list(range(len(body["content"].split()) + body["content"].count("|") * 2 + 2))
                    data = {"tokens": tokens}
                elif self.path == "/detokenize":
                    data = {"content": "decoded"}
                else:
                    data = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]}
                raw = json.dumps(data).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *_):
                pass

        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), StubUpstream)
        t_up = threading.Thread(target=self.upstream.serve_forever, daemon=True)
        t_up.start()
        self.addCleanup(self.upstream.server_close)
        self.addCleanup(t_up.join)
        self.addCleanup(self.upstream.shutdown)

        class StubWorker:
            def __init__(self, model, ctx, use_ssd=False, ram_budget_gb=None, load_options=None):
                self.model = model
                self.ctx = ctx
                self.load_options = dict(load_options or {})
                self.use_ssd = use_ssd
                self.ram_budget_gb = ram_budget_gb
                self.port = parent.upstream.server_port
                self.state = "ready"
                self.model_bytes = 128
                self.process = self
                self.pid = 999999
                self.stopped = False

            def poll(self):
                return 0 if self.stopped else None

            def ready(self, cancelled=None):
                self.state = "ready"

            def stop(self):
                self.stopped = True

        self.worker_patch = patch.object(web, "Worker", StubWorker)
        self.worker_patch.start()
        self.addCleanup(self.worker_patch.stop)

        self.gateway = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
        self.gateway.engine = self.engine
        t_gw = threading.Thread(target=self.gateway.serve_forever, daemon=True)
        t_gw.start()
        self.addCleanup(self.engine.shutdown)
        self.addCleanup(self.gateway.server_close)
        self.addCleanup(t_gw.join)
        self.addCleanup(self.gateway.shutdown)

    def _call(self, method, path, body=None, port=None):
        conn = HTTPConnection("127.0.0.1", port or self.gateway.server_port, timeout=5)
        try:
            conn.request(method, path, json.dumps(body) if body is not None else None,
                         {"Content-Type": "application/json"})
            res = conn.getresponse()
            raw = res.read()
            if "application/json" in res.getheader("Content-Type", ""):
                return res.status, json.loads(raw)
            return res.status, raw
        finally:
            conn.close()

    def test_unlimited_mlx_uses_native_window_unless_explicitly_configured(self):
        mlx = web.Model("mlx/test", "test", "mlx", self.root, native_context=32768, architecture="qwen4_moe")
        self.engine.library[mlx.id] = mlx
        params = {"max_tokens": -1, "overflow_policy": "truncate"}
        self.assertEqual(self.engine.load_options(self.model, params), {})  # GGUF reserves its cache at load.
        with tempfile.TemporaryDirectory() as tmp:
            explicit = web.Engine(Path(tmp), "cpu", 4096)
            self.assertEqual(explicit.load_options(mlx, params), {})
            explicit.shutdown()
        status, _ = self._call("POST", "/api/settings", {
            "scope": "chat", "model": mlx.id, "params": params, "apply": True,
        })
        self.assertEqual(status, 200)
        loaded = self.engine.worker
        self.assertEqual(loaded.ctx, 32768)
        request = {"model": mlx.id, "messages": [{"role": "user", "content": "hello"}]}
        for overrides, window, cap in (({}, 32768, -1), ({"context_length": 2048}, 2048, -1),
                                       ({"max_tokens": 11}, 4096, 11)):
            status, result = self._call("POST", "/v1/chat/completions", dict(request, **overrides))
            self.assertEqual(status, 200, result)
            self.assertEqual(self.engine.worker.ctx, window)
            self.assertEqual(self.upstream_requests[-1][1]["max_tokens"], cap)
            if not overrides:
                self.assertIs(self.engine.worker, loaded)
        self.assertEqual(self.engine.settings.get_model_params("chat", mlx.id), params)

    def test_eject_only_idle_chat_worker_and_reload_on_next_request(self):
        model = {"model": self.model.id}
        body = dict(model, messages=[{"role": "user", "content": "hello"}])
        self.assertEqual(self._call("POST", "/v1/chat/completions", body)[0], 200)
        worker = self.engine.worker
        self.assertEqual(self._call("GET", "/api/chat/runtime")[1]["active"], self.model.id)
        self.assertEqual(self._call("POST", "/api/chat/eject", {})[0], 400)
        self.assertEqual(self._call("POST", "/api/chat/eject", {"model": "other"})[0], 409)
        with self.engine.scheduler.schedule(self.model.id, lambda: False):
            self.assertEqual(self._call("POST", "/api/chat/eject", model)[0], 409)
        self.assertFalse(worker.stopped)
        status, result = self._call("POST", "/api/chat/eject", model)
        self.assertEqual(status, 200)
        self.assertTrue(worker.stopped)
        self.assertIsNone(result["active"])
        self.assertEqual(result["workers"], [])
        self.assertEqual(self._call("POST", "/v1/chat/completions", body)[0], 200)
        self.assertIsNot(self.engine.worker, worker)

    def test_count_and_generate_use_same_template_settings_and_history(self):
        messages = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "answer", "reasoning_content": "previous"},
            {"role": "user", "content": "next"},
        ]
        options = {"enable_thinking": False, "preserve_thinking": True, "reasoning_effort": "high"}
        request = {"model": self.model.id, "messages": messages, "max_input_tokens": 200,
                   "chat_template_kwargs": options}
        status, response = self._call("POST", "/v1/chat/completions", request)
        self.assertEqual(status, 200, response)
        requests = dict(self.upstream_requests)
        for path in ("/apply-template", "/v1/chat/completions"):
            self.assertEqual(requests[path]["messages"], messages)
            self.assertEqual(requests[path]["chat_template_kwargs"], options)
        request["chat_template_kwargs"] = {"messages": []}
        self.assertEqual(self._call("POST", "/v1/chat/completions", request)[0], 400)

    def test_settings_presets_max_input_tokens_and_server_defaults(self):
        # 1. Settings & Presets endpoints
        status, snap = self._call("GET", "/api/settings")
        self.assertEqual(status, 200)
        self.assertEqual(snap["chat_models"], {})

        status, res = self._call("POST", "/api/settings", {
            "scope": "chat", "model": self.model.id,
            "params": {"temperature": 0.25, "max_input_tokens": 10, "overflow_policy": "error", "top_k": 15},
        })
        self.assertEqual(status, 200)
        self.assertEqual(res["params"]["temperature"], 0.25)

        status, preset_res = self._call("POST", "/api/presets", {
            "name": "Server Coding",
            "params": {"context_length": 2048, "temperature": 0.1, "system_prompt": "Code cleanly.", "max_tokens": 64, "stop": ["END"]},
        })
        self.assertEqual(status, 200)
        preset_id = preset_res["preset"]["id"]
        self.assertEqual(self._call("POST", "/api/presets/apply", {
            "preset_id": preset_id, "scope": "server", "model": self.model.id,
        })[0], 200)

        # 2. Overflow policy 'error' returns 400 when prompt exceeds saved max_input_tokens (10)
        long_msgs = [{"role": "user", "content": "one two three four five six seven eight nine ten eleven"}]
        status, err = self._call("POST", "/v1/chat/completions", {"model": self.model.id, "messages": long_msgs})
        self.assertEqual(status, 400)
        self.assertIn("max_input_tokens", err["error"]["message"])

        # 3. Overflow policy 'truncate' trims older turns while preserving system + latest user
        msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "old turn one two three four five"},
            {"role": "assistant", "content": "old reply six seven eight"},
            {"role": "user", "content": "now"},
        ]
        self.upstream_requests.clear()
        status, ok = self._call("POST", "/v1/chat/completions", {
            "model": self.model.id, "messages": msgs, "overflow_policy": "truncate", "max_input_tokens": 12,
        })
        self.assertEqual(status, 200)
        sent_chat = [b for p, b in self.upstream_requests if p == "/v1/chat/completions"][-1]
        self.assertEqual(sent_chat["messages"][0]["role"], "system")
        self.assertEqual(sent_chat["messages"][-1]["content"], "now")
        self.assertLess(len(sent_chat["messages"]), len(msgs))
        self.assertEqual(sent_chat["temperature"], 0.25)
        self.assertEqual(sent_chat["top_k"], 15)

        # 4. Local API server applies saved server preset & defaults for external callers
        api_port = _free_port()
        self.assertEqual(self._call("POST", "/api/server/start", {"port": api_port})[0], 200)
        self.assertEqual(self._call("POST", "/api/server/load", {"model": self.model.id})[0], 202)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            _, s = self._call("GET", "/api/server")
            if s["model_status"] == "ready":
                break
            time.sleep(0.02)
        self.assertEqual(s["active_ctx"], 2048)

        self.upstream_requests.clear()
        status, _ = self._call("POST", "/v1/chat/completions", {
            "model": self.model.id,
            "messages": [{"role": "user", "content": "hi"}],
            "context_length": 999999,  # external API client cannot alter server load context
        }, port=api_port)
        self.assertEqual(status, 200)
        srv_chat = [b for p, b in self.upstream_requests if p == "/v1/chat/completions"][-1]
        self.assertEqual(srv_chat["messages"][0], {"role": "system", "content": "Code cleanly."})
        self.assertEqual(srv_chat["messages"][1], {"role": "user", "content": "hi"})
        self.assertEqual(srv_chat["temperature"], 0.1)
        self.assertEqual(srv_chat["max_tokens"], 64)
        self.assertEqual(srv_chat["stop"], ["END"])

        # 5. Ineligible model cannot save use_ssd=True in settings, preset apply, or server load; non-dict params rejected
        status, ssd_err = self._call("POST", "/api/settings", {
            "scope": "chat", "model": self.model.id, "params": {"use_ssd": True},
        })
        self.assertEqual(status, 400)
        self.assertIn("InferSSD", ssd_err["error"]["message"])

        self.assertEqual(self._call("POST", "/api/settings", {
            "scope": "chat", "model": self.model.id, "params": [],
        })[0], 400)
        self.assertEqual(self._call("POST", "/api/presets", {"name": "Bad", "params": []})[0], 400)

        status, ssd_preset = self._call("POST", "/api/presets", {
            "name": "SSD Preset", "params": {"use_ssd": True, "ram_budget_gb": 8.0},
        })
        self.assertEqual(status, 200)
        status, apply_ssd_err = self._call("POST", "/api/presets/apply", {
            "preset_id": ssd_preset["preset"]["id"], "scope": "chat", "model": self.model.id,
        })
        self.assertEqual(status, 400)
        self.assertIn("InferSSD", apply_ssd_err["error"]["message"])
        self.assertNotIn("use_ssd", self.engine.settings.get_model_params("chat", self.model.id))

        status, srv_ssd_err = self._call("POST", "/api/server/load", {
            "model": self.model.id, "params": {"use_ssd": True, "temperature": 0.4},
        })
        self.assertEqual(status, 400)
        self.assertIn("SSD", srv_ssd_err["error"]["message"])
        self.assertNotIn("use_ssd", self.engine.settings.get_model_params("server", self.model.id))

        # 6. Truncate without max_input_tokens when max_tokens >= context_length does not collapse prompt limit to 1
        self.upstream_requests.clear()
        status, _ = self._call("POST", "/v1/chat/completions", {
            "model": self.model.id,
            "messages": [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "old " * 80},
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": "final short question"},
            ],
            "context_length": 256, "max_tokens": 512, "overflow_policy": "truncate",
        })
        self.assertEqual(status, 200)
        trunc_sent = [b for p, b in self.upstream_requests if p == "/v1/chat/completions"][-1]
        self.assertEqual(trunc_sent["messages"][-1]["content"], "final short question")

    def test_ssd_stream_missing_tokens_reports_clear_note(self):
        handler = web.Handler.__new__(web.Handler)
        worker = type("W", (), {"use_ssd": True})()
        out = handler.native_trace(worker, {
            "__verbose": {"prompt": "<|im_start|>user\nhi<|im_end|>", "tokens": []},
            "usage": {"completion_tokens": 5},
        }, streamed=True)
        self.assertIsNone(out["raw"]["response"])
        self.assertIn("InferSSD", out["raw"]["note"])

    def test_server_css_does_not_override_embedded_params_editor(self):
        status, html_raw = self._call("GET", "/")
        self.assertEqual(status, 200)
        html = html_raw.decode("utf-8")
        self.assertLess(html.index('/server.css"'), html.index('/params.css"'))
        for elem_id in ('id="server-port"', 'id="server-model"', 'id="server-budget"', 'id="server-params-mount"'):
            self.assertIn(elem_id, html)

        status, srv_css_raw = self._call("GET", "/server.css")
        self.assertEqual(status, 200)
        srv_css = re.sub(r"/\*.*?\*/", "", srv_css_raw.decode("utf-8"), flags=re.S)

        status, params_css_raw = self._call("GET", "/params.css")
        self.assertEqual(status, 200)
        params_css = params_css_raw.decode("utf-8")
        self.assertIn(".params-preset-bar select", params_css)
        self.assertIn(".params-preset-bar input", params_css)
        self.assertIn("width:auto", params_css.replace(" ", ""))
        self.assertIn(".param-field input", params_css)

        pending = [srv_css]
        rules = []
        while pending:
            chunk = pending.pop(0)
            idx = 0
            while idx < len(chunk):
                brace = chunk.find("{", idx)
                if brace == -1:
                    break
                header = chunk[idx:brace].strip()
                depth = 1
                pos = brace + 1
                while pos < len(chunk) and depth > 0:
                    if chunk[pos] == "{":
                        depth += 1
                    elif chunk[pos] == "}":
                        depth -= 1
                    pos += 1
                body = chunk[brace + 1:pos - 1]
                if header.startswith("@"):
                    pending.append(body)
                else:
                    parts = [
                        re.sub(r"\s+", " ", s.strip())
                        for s in re.split(r",(?![^()]*\))", header)
                        if s.strip()
                    ]
                    rules.append((parts, body))
                idx = pos

        for parts, _body in rules:
            for sel in parts:
                if re.search(r"#server-dialog\b.*\b(?:input|select)\b", sel):
                    self.assertIn(
                        ".server-params-mount",
                        sel,
                        f"Broad server.css selector {sel!r} overrides embedded params editor controls",
                    )

        scoped = [body for parts, body in rules if {"#server-port", "#server-model", "#server-budget"}.issubset(parts)]
        self.assertTrue(scoped, "Expected server.css rule scoped to #server-port, #server-model, #server-budget")
        self.assertIn("margin-top:6px", scoped[0].replace(" ", ""))

    def test_web_ui_assets_and_frontend_flows(self):
        status, html = self._call("GET", "/")
        self.assertEqual(status, 200)
        text = html.decode()
        for snippet in ("/params.js", "/params.css", 'id="params-dialog"', 'id="raw-dialog"', 'id="system-prompt"'):
            self.assertIn(snippet, text)
        node = shutil.which("node")
        if node:
            js_probe = r"""
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');

function makeClassList(el) {
  const set = new Set();
  return {
    toggle(name, force) {
      if (force === undefined) { if (set.has(name)) set.delete(name); else set.add(name); }
      else if (force) set.add(name); else set.delete(name);
      el._classes = [...set];
    },
    contains(name) { return set.has(name); },
  };
}
function makeEl(tag = 'div', id = '') {
  const el = {
    tagName: tag.toUpperCase(),
    id,
    value: '',
    checked: false,
    hidden: false,
    disabled: false,
    open: false,
    rows: 1,
    textContent: '',
    placeholder: '',
    title: '',
    maxLength: 0,
    style: {},
    dataset: {},
    validity: { valid: true, badInput: false },
    children: [],
    options: [],
    listeners: {},
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
    async dispatch(type, ev = {}) {
      ev.target ||= this; ev.currentTarget ||= this; ev.preventDefault ||= () => {};
      if (typeof this['on' + type] === 'function') await this['on' + type](ev);
      for (const fn of (this.listeners[type] || [])) await fn(ev);
    },
    append(...items) { for (const x of items) if (x && typeof x === 'object') this.children.push(x); },
    replaceChildren(...items) { this.children = items.filter(x => x && typeof x === 'object'); },
    add(opt) {
      this.options.push(opt);
      this.children.push(opt);
      if (this.options.length === 1 && !this.value) this.value = opt.value;
    },
    setAttribute(k, v) { this.attrs ||= {}; this.attrs[k] = String(v); },
    removeAttribute(k) { if (this.attrs) delete this.attrs[k]; },
    querySelectorAll() { return []; },
    querySelector(sel) {
      if (['button', 'progress'].includes(sel)) return this.children.find(c => c.tagName === sel.toUpperCase()) || null;
      return null;
    },
    closest() { return null; },
    getBoundingClientRect() { return { right: 100, bottom: 20 }; },
    reportValidity() { return this.validity.valid !== false; },
    showModal() { this.open = true; },
    close() { this.open = false; for (const fn of (this.listeners.close || [])) fn({}); },
    focus() {},
    select() {},
  };
  el.classList = makeClassList(el);
  return el;
}

const byId = new Map();
function node(id) {
  if (!byId.has(id)) byId.set(id, makeEl('div', id));
  return byId.get(id);
}
for (const selId of ['models', 'server-model']) node(selId).tagName = 'SELECT';
for (const chkId of ['ssd-toggle', 'server-ssd']) node(chkId).tagName = 'INPUT';
node('server-port').value = '1234';
node('server-ssd-options').hidden = true;

const winListeners = {};
const doc = {
  activeElement: null,
  getElementById: node,
  querySelectorAll() { return []; },
  addEventListener() {},
  createElement(tag) { return makeEl(tag); },
  createElementNS(_ns, tag) { return makeEl(tag); },
  createTextNode(t) { return { nodeType: 3, textContent: String(t) }; },
  body: makeEl('body'),
};
function Option(text, value) { return { tagName: 'OPTION', textContent: text, value: value === undefined ? text : value, title: '' }; }
function CustomEvent(type, init = {}) { return { type, detail: init.detail }; }

const saved = new Map();
const serverState = {
  settings: { version: 1, chat_models: {}, server_models: {}, presets: {}, defaults: {} },
  apiServer: {
    running: true, port: 1234, base_url: 'http://127.0.0.1:1234/v1',
    max_models: 2, workers: [], scheduler: {mode:'single', running:[], waiting:[]},
    model_status: 'unloaded', model_id: null, error: null, loaded_params: {},
    ssd_available: true, active_ctx: null, model_bytes: null, rss_bytes: null,
    models: [
      { id: 'm1', name: 'Model One', backend: 'metal', native_context: 8192, ssd: { eligibleMoE: true }, available: true },
      { id: 'm2', name: 'Model Two', backend: 'mlx', native_context: 32768, ssd: { eligibleMoE: false }, available: true },
    ],
  },
  chatsSent: [],
  serverLoads: [],
};

function makeJsonRes(data, status = 200) {
  return { ok: status >= 200 && status < 300, status, statusText: 'OK', async json() { return data; }, async text() { return JSON.stringify(data); } };
}
const rawTrace = {
  prompt: '<|im_start|>system\nModel default instructions<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n',
  response: '<think>plan</think>Hello!<|im_end|>',
  response_token_ids: [10, 20, 30],
};

const fetchMock = async (url, opts = {}) => {
  const body = opts.body ? JSON.parse(opts.body) : null;
  if (url === '/api/models') {
    return makeJsonRes({
      models: serverState.apiServer.models, active: 'm1', status: 'ready',
      default_ctx: 4096, active_ctx: 4096, ssd_available: true, ssd_active: false,
      model_bytes: 1024, rss_bytes: 2048,
    });
  }
  if (url === '/api/settings' && !opts.method) {
    return makeJsonRes({
      chat_models: serverState.settings.chat_models,
      server_models: serverState.settings.server_models,
      presets: serverState.settings.presets,
      defaults: {},
    });
  }
  if (url === '/api/settings' && opts.method === 'POST') {
    const bucket = body.scope === 'server' ? 'server_models' : 'chat_models';
    if (body.action === 'reset') {
      delete serverState.settings[bucket][body.model];
    } else {
      const next = body.replace ? {} : { ...(serverState.settings[bucket][body.model] || {}) };
      for (const [k, v] of Object.entries(body.params || {})) {
        if (v === null) delete next[k]; else next[k] = v;
      }
      if (Object.keys(next).length) serverState.settings[bucket][body.model] = next;
      else delete serverState.settings[bucket][body.model];
    }
    return makeJsonRes({ scope: body.scope, model: body.model, params: serverState.settings[bucket][body.model] || {}, settings: serverState.settings });
  }
  if (url === '/api/presets') {
    const id = body.preset_id || body.name.toLowerCase().replace(/[^a-z0-9]+/g, '-');
    const entry = { id, name: body.name, params: { ...(body.params || {}) }, updated_at: Date.now() };
    serverState.settings.presets[id] = entry;
    return makeJsonRes({ preset: entry, settings: serverState.settings });
  }
  if (url === '/api/presets/apply') {
    const bucket = body.scope === 'server' ? 'server_models' : 'chat_models';
    const preset = serverState.settings.presets[body.preset_id];
    serverState.settings[bucket][body.model] = { ...(preset.params || {}) };
    return makeJsonRes({ scope: body.scope, model: body.model, params: serverState.settings[bucket][body.model], settings: serverState.settings });
  }
  if (url === '/api/presets/delete') {
    delete serverState.settings.presets[body.preset_id];
    return makeJsonRes({ deleted: body.preset_id, settings: serverState.settings });
  }
  if (url === '/api/server' && !opts.method) return makeJsonRes(serverState.apiServer);
  if (url === '/api/server/unload') {
    serverState.apiServer.workers = serverState.apiServer.workers.filter(w => w.model_id !== body.model);
    serverState.apiServer.scheduler.mode = 'single';
    return makeJsonRes(serverState.apiServer);
  }
  if (url === '/api/server/load') {
    serverState.serverLoads.push(body);
    if (body.params) {
      const next = { ...(serverState.settings.server_models[body.model] || {}) };
      for (const [k, v] of Object.entries(body.params)) {
        if (v === null) delete next[k]; else next[k] = v;
      }
      serverState.settings.server_models[body.model] = next;
    }
    serverState.apiServer.model_status = 'loading';
    serverState.apiServer.model_id = body.model;
    serverState.apiServer.workers.push({ model_id:body.model, model_status:'ready', active_ctx:body.params.context_length });
    if (serverState.apiServer.workers.length === 2) serverState.apiServer.scheduler.mode = 'multi';
    return makeJsonRes(serverState.apiServer, 202);
  }
  if (url === '/v1/chat/completions') {
    serverState.chatsSent.push(body);
    let done = false;
    const ev = JSON.stringify({ choices: [{ delta: { content: '<|im_start|>assistant\n<think>plan</think>Hello!<|im_end|>' }, finish_reason: 'stop' }], raw: rawTrace });
    return {
      ok: true,
      body: {
        getReader() {
          return {
            async read() {
              if (done) return { done: true };
              done = true;
              return { value: Buffer.from('data: ' + ev + '\n\ndata: [DONE]\n\n'), done: false };
            },
            releaseLock() {},
          };
        },
      },
    };
  }
  throw new Error('Unexpected fetch: ' + url);
};

const windowObj = {
  addEventListener(type, fn) { (winListeners[type] ||= []).push(fn); },
  dispatchEvent(ev) { for (const fn of (winListeners[ev.type] || [])) fn(ev); },
};
const context = {
  document: doc, window: windowObj, Option, CustomEvent, Event: function(t){ return { type: t }; },
  localStorage: { getItem: k => saved.get(k), setItem: (k, v) => saved.set(k, v) },
  crypto: require('crypto').webcrypto, console, Intl, AbortController, TextDecoder, performance,
  setTimeout, clearTimeout, setInterval() { return 1; }, clearInterval() {}, requestAnimationFrame(fn) { fn(); },
  navigator: { clipboard: { writeText: async () => {} } }, fetch: fetchMock,
};
context.window.LMengineParams = undefined;
vm.createContext(context);
vm.runInContext(fs.readFileSync('web/params.js', 'utf8'), context);
vm.runInContext(fs.readFileSync('web/markdown.js', 'utf8'), context);
context.LMengineParams = context.window.LMengineParams;
vm.runInContext(fs.readFileSync('web/app.js', 'utf8').replace('renderAll(); poll(); setInterval(poll, 2000);', 'renderAll();'), context);
vm.runInContext(fs.readFileSync('web/server.js', 'utf8'), context);

function findControl(root, paramKey) {
  const stack = [root];
  while (stack.length) {
    const cur = stack.pop();
    if (cur?.dataset?.paramKey === paramKey) return cur;
    for (const c of (cur?.children || [])) stack.push(c);
  }
  return null;
}
function findButton(root, text) {
  const stack = [root];
  while (stack.length) {
    const cur = stack.pop();
    if (cur?.tagName === 'BUTTON' && cur.textContent === text) return cur;
    for (const c of (cur?.children || [])) stack.push(c);
  }
  return null;
}

(async () => {
  await vm.runInContext('poll()', context);
  assert.strictEqual(vm.runInContext('current().model', context), 'm1');

  // 1. Clean turn tokens & reasoning extraction across Gemma, ChatML & Harmony
  const r1 = vm.runInContext("displayParts({content: '<|channel>thought\\nplan step\\n<channel|><|turn>model\\nHello!<turn|>', reasoning: ''})", context);
  assert.strictEqual(r1.reasoning, 'plan step');
  assert.strictEqual(r1.answer.trim(), 'Hello!');
  const r2 = vm.runInContext("displayParts({content: '<|im_start|>assistant\\n<think>reason</think>Final<|im_end|>', reasoning: ''})", context);
  assert.strictEqual(r2.reasoning, 'reason');
  assert.strictEqual(r2.answer.trim(), 'Final');
  const r3 = vm.runInContext("displayParts({content: '<|start|>assistant<|channel|>final<|message|>Harmony ok<|return|>', reasoning: ''})", context);
  assert.strictEqual(r3.answer.trim(), 'Harmony ok');
  const r4 = vm.runInContext("displayParts({content: '<|channel>thought\\nthink<channel|><|channel>final\\nDone<turn|>', reasoning: ''})", context);
  assert.strictEqual(r4.reasoning, 'think');
  assert.strictEqual(r4.answer.trim(), 'Done');
  const r5 = vm.runInContext("displayParts({content: '<|start|>assistant<|channel|>analysis<|message|>plan<|end|><|start|>assistant<|channel|>final<|message|>Answer<|return|>', reasoning: ''})", context);
  assert.strictEqual(r5.reasoning, 'plan');
  assert.strictEqual(r5.answer.trim(), 'Answer');
  const r6 = vm.runInContext("displayParts({content: '<|channel|>thought\\nthink2<|channel|>final\\nOk', reasoning: ''})", context);
  assert.strictEqual(r6.reasoning, 'think2');
  assert.strictEqual(r6.answer.trim(), 'Ok');

  // 2. Chat Parameters + Presets + System Prompt fallback/override
  await node('params-open').onclick();
  assert.strictEqual(node('params-dialog').open, true);
  const chatMount = node('chat-params-mount');
  findControl(chatMount, 'system_prompt').value = 'Model default instructions';
  findControl(chatMount, 'context_length').value = '2048';
  findControl(chatMount, 'max_input_tokens').value = '1024';
  findControl(chatMount, 'max_tokens').value = '-1';
  findControl(chatMount, 'overflow_policy').value = 'truncate';
  findControl(chatMount, 'temperature').value = '0.25';
  await findButton(chatMount, 'Save parameters').dispatch('click');

  // New chat has empty chat.systemPrompt, falls back to model default and updates UI hint/badge
  await node('new-chat').onclick();
  assert.strictEqual(vm.runInContext('current().systemPrompt', context), '');
  assert.strictEqual(node('system-prompt').value, '');
  assert.ok(node('system-prompt').placeholder.includes('Model default instructions'));
  assert.strictEqual(node('system-prompt-badge').textContent, 'Model default');

  node('prompt').value = 'Hi';
  await vm.runInContext('send()', context);
  const sent1 = serverState.chatsSent.at(-1);
  assert.strictEqual(sent1.messages[0].role, 'system');
  assert.strictEqual(sent1.messages[0].content, 'Model default instructions');
  assert.strictEqual(sent1.context_length, 2048);
  assert.strictEqual(sent1.max_input_tokens, 1024);
  assert.strictEqual(sent1.max_tokens, -1);
  assert.match(vm.runInContext('lengthNotice({outputCap:-1,contextWindow:2048,usage:{prompt_tokens:400,completion_tokens:1648}})', context), /Context window full/);
  assert.match(vm.runInContext('lengthNotice({outputCap:10,contextWindow:2048,usage:{completion_tokens:10}})', context), /Output cap reached/);
  assert.match(vm.runInContext('lengthNotice({outputCap:20,contextWindow:100,usage:{total_tokens:99,completion_tokens:5},inference:{latent_steps:1}})', context), /Context window full/);
  assert.strictEqual(sent1.overflow_policy, 'truncate');
  assert.strictEqual(sent1.temperature, 0.25);
  assert.strictEqual(sent1.include_raw, true);

  // Raw dialog displays complete prompt & response with turn tokens
  vm.runInContext('showRaw(current().messages.at(-1))', context);
  assert.strictEqual(node('raw-prompt').textContent, rawTrace.prompt);
  assert.strictEqual(node('raw-response').textContent, rawTrace.response);
  assert.ok(node('raw-note').textContent.includes('3 generated tokens'));

  // Per-chat systemPrompt overrides model default, and clearing restores model default
  node('system-prompt').value = 'Chat override instructions';
  await node('system-prompt').dispatch('input');
  assert.strictEqual(node('system-prompt-badge').textContent, 'Custom');
  node('prompt').value = 'Second';
  await vm.runInContext('send()', context);
  assert.strictEqual(serverState.chatsSent.at(-1).messages[0].content, 'Chat override instructions');
  assert.strictEqual(serverState.chatsSent.at(-1).messages[2].content, 'Hello!');

  node('system-prompt').value = '';
  await node('system-prompt').dispatch('input');
  assert.strictEqual(node('system-prompt-badge').textContent, 'Model default');

  // Switching to m2 (no saved system_prompt) clears Model default badge & placeholder
  node('models').value = 'm2';
  await node('models').dispatch('change');
  assert.strictEqual(node('system-prompt-badge').hidden, true);
  assert.strictEqual(node('system-prompt').placeholder, 'e.g. Give clear, concise answers.');

  // Switching back to m1 restores Model default badge & placeholder
  node('models').value = 'm1';
  await node('models').dispatch('change');
  assert.strictEqual(node('system-prompt-badge').textContent, 'Model default');
  assert.ok(node('system-prompt').placeholder.includes('Model default instructions'));

  // Switching conversations via chooseChat syncs chatParamsEditor model & dry_penalty_last_n min is 0
  const findByClass = (root, cls) => {
    const stack = [root];
    while (stack.length) {
      const cur = stack.pop();
      if (cur?.className?.split?.(/\s+/).includes(cls) || cur?.classList?.contains(cls)) return cur;
      for (const c of (cur?.children || [])) stack.push(c);
    }
  };
  assert.strictEqual(findControl(chatMount, 'dry_penalty_last_n').min, '0');
  findControl(chatMount, 'gpu_layers').value = '9999999999999999999999';
  await findButton(chatMount, 'Save parameters').dispatch('click');
  assert.ok(findByClass(chatMount, 'params-status').textContent.includes('GPU offload layers'));
  findControl(chatMount, 'gpu_layers').value = '';
  vm.runInContext('state.chats[1].model = "m2"; chooseChat(state.chats[1].id);', context);
  assert.strictEqual(node('system-prompt-badge').hidden, true);
  assert.ok(findByClass(chatMount, 'params-badge').textContent.includes('Model Two'));
  vm.runInContext('chooseChat(state.chats[0].id);', context);

  // Save as preset and apply to Server model
  const presetInput = (() => {
    const stack = [chatMount];
    while (stack.length) {
      const cur = stack.pop();
      if (cur?.attrs?.['aria-label'] === 'New preset name') return cur;
      for (const c of (cur?.children || [])) stack.push(c);
    }
  })();
  presetInput.value = 'Deterministic Coding';
  await findButton(chatMount, 'Save as preset').dispatch('click');
  assert.ok(serverState.settings.presets['deterministic-coding']);

  // 3. Local Server dialog: presets, parameters, invalid RAM budget guard, load clears dirty
  await node('server-open').dispatch('click');
  node('server-model').value = 'm1';
  await node('server-model').dispatch('change');
  const srvMount = node('server-params-mount');
  const presetSelect = (() => {
    const stack = [srvMount];
    while (stack.length) {
      const cur = stack.pop();
      if (cur?.attrs?.['aria-label'] === 'Saved presets') return cur;
      for (const c of (cur?.children || [])) stack.push(c);
    }
  })();
  presetSelect.value = 'deterministic-coding';
  await findButton(srvMount, 'Apply preset').dispatch('click');
  assert.strictEqual(serverState.settings.server_models.m1.context_length, 2048);

  // Guard invalid non-finite RAM budget in server.js (does not mutate settings or call load)
  node('server-ssd-options').hidden = false;
  node('server-ssd').checked = true;
  node('server-budget').value = 'abc';
  await findButton(srvMount, 'Save parameters').dispatch('click');
  assert.strictEqual(serverState.serverLoads.length, 0);
  assert.strictEqual(serverState.settings.server_models.m1.ram_budget_gb, undefined);
  assert.ok(findByClass(srvMount, 'params-status').textContent.includes('RAM budget'));

  node('server-budget').value = '16';
  findControl(srvMount, 'temperature').value = '0.15';
  await findButton(srvMount, 'Save parameters').dispatch('click');
  assert.strictEqual(serverState.settings.server_models.m1.ram_budget_gb, 16);

  // Dirty badge appears on edit and clears on Server Load
  findControl(srvMount, 'max_tokens').value = '256';
  await findControl(srvMount, 'max_tokens').dispatch('input');
  assert.strictEqual(findByClass(srvMount, 'params-dirty-badge').hidden, false);
  await node('server-load').dispatch('click');
  assert.strictEqual(serverState.serverLoads.length, 1);
  assert.strictEqual(serverState.serverLoads[0].params.max_tokens, 256);
  assert.strictEqual(serverState.serverLoads[0].params.ram_budget_gb, 16);
  assert.strictEqual(findByClass(srvMount, 'params-dirty-badge').hidden, true);

  // Delete preset and Reset server model parameters
  presetSelect.value = 'deterministic-coding';
  await presetSelect.dispatch('change');
  const srvPresetInput = (() => {
    const stack = [srvMount];
    while (stack.length) {
      const cur = stack.pop();
      if (cur?.attrs?.['aria-label'] === 'New preset name') return cur;
      for (const c of (cur?.children || [])) stack.push(c);
    }
  })();
  assert.ok(srvPresetInput.placeholder.includes('Deterministic Coding'));
  await findButton(srvMount, 'Delete').dispatch('click');
  assert.strictEqual(serverState.settings.presets['deterministic-coding'], undefined);
  assert.strictEqual(srvPresetInput.placeholder, 'Preset name…');
  await findButton(srvMount, 'Reset to defaults').dispatch('click');
  assert.strictEqual(serverState.settings.server_models.m1, undefined);

  // Selecting another model keeps the first worker accessible. Unload is scoped to its row.
  node('server-model').value = 'm2';
  await node('server-model').dispatch('change');
  assert.strictEqual(node('server-load').textContent, 'Load second model');
  assert.strictEqual(node('server-load').disabled, false);
  await node('server-load').dispatch('click');
  assert.strictEqual(node('server-workers').children.length, 2);
  assert.ok(node('server-scheduler').textContent.includes('Multi-model'));
  await node('server-workers').children[0].children[0].dispatch('click');
  assert.strictEqual(node('server-model-id').textContent, 'm1');
  assert.ok(node('server-example').textContent.includes('"model":"m1"'));
  await node('server-workers').children[0].children[1].dispatch('click');
  assert.deepStrictEqual(serverState.apiServer.workers.map(w => w.model_id), ['m2']);
  assert.ok(node('server-scheduler').textContent.includes('Single model'));

  // Hold both requests open. Stopping the current conversation must not abort its neighbor.
  const pending = [];
  context.fetch = (url, opts) => {
    if (url !== '/v1/chat/completions') return fetchMock(url, opts);
    return new Promise((resolve, reject) => {
      pending.push({signal:opts.signal, finish:() => resolve(fetchMock(url, opts))});
      opts.signal.addEventListener('abort', () => reject(new Error('Stopped')));
    });
  };
  node('prompt').value = 'First stream';
  const first = vm.runInContext('send()', context);
  await node('new-chat').onclick();
  node('models').value = 'm2';
  await node('models').dispatch('change');
  node('prompt').value = 'Second stream';
  await node('prompt').dispatch('input');
  assert.strictEqual(node('send').disabled, false);
  const second = vm.runInContext('send()', context);
  await new Promise(resolve => setImmediate(resolve));
  assert.strictEqual(pending.length, 2);
  await vm.runInContext('send()', context);
  await second;
  assert.ok(pending[1].signal.aborted);
  assert.ok(!pending[0].signal.aborted);
  pending[0].finish();
  await first;
  assert.strictEqual(vm.runInContext('running.size', context), 0);
})().catch(e => { console.error(e); process.exitCode = 1; });
"""
            res = subprocess.run([node, "-e", js_probe], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)


class ReferenceAdvancedParamsTests(unittest.TestCase):
    def test_reference_engine_sampling_stop_overflow_and_unlimited_max_tokens(self):
        import torch

        class ToyModel:
            def parameters(self):
                return iter([torch.zeros(1)])

        class CountingTokenizer:
            eos_token_id = 3
            def encode(self, text, add_special_tokens=True):
                return [1] * (len(text.split()) + 1)
            def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
                vocab = {0: "alpha ", 1: "STOP ", 2: "tail ", 3: ""}
                return "".join(vocab.get(i, "") for i in ids if not (skip_special_tokens and i == 3))

        class ToyBackend:
            @staticmethod
            def forward_tokens(model, ids, state=None):
                step = 0 if state is None else state
                logits = torch.full((*ids.shape, 4), -100.)
                logits[..., 0 if step == 0 else (1 if step == 1 else 2)] = 100.
                return logits, step + 1

        engine = reference.ReferenceEngine(ToyModel(), ToyBackend, CountingTokenizer(), "toy", ctx=24)
        # Truncate drops older turn
        chunks = list(engine.reply({
            "model": "toy",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "one two three four five six seven eight nine ten"},
                {"role": "user", "content": "hi"},
            ],
            "max_input_tokens": 10,
            "overflow_policy": "truncate",
            "max_tokens": -1,
            "stop": ["STOP"],
            "include_raw": True,
        }))
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        self.assertEqual(content, "alpha ")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        self.assertIn("raw", chunks[-1])

        # Truncate with both max_input_tokens and positive max_tokens also respects ctx headroom
        chunks2 = list(engine.reply({
            "model": "toy",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "one two three four five six seven"},
                {"role": "assistant", "content": "old reply"},
                {"role": "user", "content": "hi"},
            ],
            "max_input_tokens": 20,
            "overflow_policy": "truncate",
            "max_tokens": 14,
            "stop": ["STOP"],
        }))
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks2), "alpha ")

        # Truncate when max_tokens >= ctx clamps generation tokens instead of rejecting
        chunks3 = list(engine.reply({
            "model": "toy",
            "messages": [{"role": "user", "content": "hi"}],
            "overflow_policy": "truncate",
            "max_tokens": 512,
            "stop": ["STOP"],
        }))
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks3), "alpha ")

    def test_coconut_engine_truncate_respects_max_tokens_and_ctx_headroom(self):
        import torch

        class ToyCoconutBase:
            def __init__(self):
                self.embed = torch.nn.Embedding(16, 4)

            def get_input_embeddings(self):
                return self.embed

            def lm_head(self, hidden):
                logits = torch.full((*hidden.shape[:2], 4), -100.)
                logits[..., 3] = 100.  # immediate EOS
                return logits

        class ToyCoconutModel:
            def __init__(self):
                self.base = ToyCoconutBase()

            def prepare(self, ids, _empty, bos_id):
                return ids, self.base.get_input_embeddings()(ids)

            def hidden(self, token_ids, embeds):
                return embeds

        class CoconutTokenizer:
            bos_token_id = 0
            eos_token_id = 3

            def encode(self, text, add_special_tokens=True):
                return [1] * (len(text.split()) + 1)

            def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
                return "".join("" if (skip_special_tokens and i == 3) else "<eos>" if i == 3 else "ok" for i in ids)

        engine = coconut_server.CoconutEngine(ToyCoconutModel(), CoconutTokenizer(), torch.device("cpu"), "coco", ctx=28)
        chunks = list(engine.reply({
            "model": "coco",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "old " * 15},
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": "hi"},
            ],
            "max_input_tokens": 24,
            "overflow_policy": "truncate",
            "max_tokens": 12,
            "include_raw": True,
        }))
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(chunks[-1]["raw"]["latent_slots"], 1)


if __name__ == "__main__":
    unittest.main()
