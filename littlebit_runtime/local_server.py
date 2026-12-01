"""An explicitly enabled, keyless, loopback OpenAI chat API."""
from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
import math
import threading
from urllib.parse import urlsplit

from .parameters import GENERATION_KEYS, LOAD_KEYS, split_load_options, validate_params
from .web import Engine, Handler, reject_json_constant


class ServerError(ValueError):
    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.status_code = status_code


class APIEngine(Engine):
    """Requests can use the explicitly loaded worker, never load another model."""
    def select(self, model, **kwargs):
        worker = self.worker
        if (self.closing.is_set() or not self.service.ready() or worker is None or
                worker.model != model or worker.process.poll() is not None):
            raise ValueError("Load a model in the Local server panel first")
        return worker


class APIHandler(Handler):
    _settings_scope = "server"

    def do_GET(self):
        if not self.loopback():
            return
        service = self.server.service
        route = urlsplit(self.path).path
        if route == "/health":
            return self.reply(200, {"status": "ok", "model_status": service.model_status})
        if route == "/v1/models":
            model = service.loaded_model()
            return self.reply(200, {"object": "list", "data": [
                {"id": model.id, "object": "model", "created": 0, "owned_by": "lmengine"}
            ] if model else []})
        self.reply(404, {"error": {"message": "Available endpoints: /v1/models and /v1/chat/completions"}})

    def do_POST(self):
        if not self.loopback():
            return
        if self.path != "/v1/chat/completions":
            return self.reply(404, {"error": {"message": "Use /v1/chat/completions for text generation"}})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4 * 1024 * 1024:
                return self.reply(413, {"error": {"message": "Chat must fit within 4 MiB"}})
            body = json.loads(self.rfile.read(size), parse_constant=reject_json_constant)
            if not isinstance(body, dict):
                raise ValueError("Expected a chat request")
            worker = self.server.service.loaded_worker()
            if worker is None:
                return self.reply(503, {"error": {"message": "No model is ready. Load one in the Local server panel."}})
            model = worker.model
            if body.get("model", model.id) != model.id:
                return self.reply(404, {"error": {"message": "This model is not loaded. Use the ID from /v1/models."}})
            body["model"] = model.id
            # Runtime placement and load config belong to the Local server panel, not external clients.
            for key in LOAD_KEYS:
                body.pop(key, None)
            body["use_ssd"] = worker.use_ssd
            body["ram_budget_gb"] = worker.ram_budget_gb
            server_cfg = self.server.service.owner.settings.get_model_params("server", model.id)
            if server_cfg:
                sys_prompt = server_cfg.get("system_prompt")
                msgs = body.get("messages")
                if isinstance(sys_prompt, str) and sys_prompt.strip() and isinstance(msgs, list) and not any(
                        isinstance(m, dict) and m.get("role") == "system" for m in msgs):
                    body["messages"] = [{"role": "system", "content": sys_prompt}] + list(msgs)
                for key in GENERATION_KEYS - {"system_prompt"}:
                    if key not in server_cfg:
                        continue
                    if key == "max_input_tokens" and isinstance(body.get("max_input_tokens"), int) and not isinstance(body.get("max_input_tokens"), bool) and body["max_input_tokens"] > 0:
                        body["max_input_tokens"] = min(body["max_input_tokens"], server_cfg["max_input_tokens"])
                    elif key not in body or body[key] is None:
                        body[key] = server_cfg[key]
        except (ValueError, TypeError) as error:
            return self.reply(400, {"error": {"message": str(error)}})
        self.chat_request(body)


class LocalServer:
    """Own a separate listener and worker so chat cannot evict the API model."""
    def __init__(self, owner):
        self.owner = owner
        self.engine = None
        self.server = None
        self.thread = None
        self.port = 1234
        self.model_status = "unloaded"
        self.model_id = None
        self.error = None
        self.loaded_params = {}
        self._control = threading.RLock()
        self._state = threading.RLock()
        self._epoch = 0
        self._cancel = threading.Event()

    def ready(self):
        with self._state:
            return self.server is not None and self.model_status == "ready"

    def loaded_model(self):
        worker = self.loaded_worker()
        return worker.model if worker else None

    def loaded_worker(self):
        with self._state:
            worker = self.engine.worker if self.engine else None
            if self.ready() and worker and worker.process.poll() is None:
                return worker
            return None

    def status(self):
        self.owner.refresh_if_due()
        with self._state:
            runtime = self.engine
            running = self.server is not None
            worker = runtime.worker if runtime else None
            if self.model_status == "ready" and (worker is None or worker.process.poll() is not None):
                self.model_status = "error"
                self.error = "The model worker stopped. Load the model again."
            result = {"running": running, "port": self.port,
                      "base_url": f"http://127.0.0.1:{self.port}/v1" if running else None,
                      "model_status": self.model_status, "model_id": self.model_id, "error": self.error,
                      "loaded_params": dict(self.loaded_params),
                      "models": [model.describe() for model in self.owner.library.values()]}
        stats = (runtime or self.owner).status()
        result.update({"model_bytes": stats["model_bytes"] if runtime else None,
                       "rss_bytes": stats["rss_bytes"] if runtime else None,
                       "default_ctx": stats.get("default_ctx", self.owner.ctx),
                       "active_ctx": stats.get("active_ctx") if runtime else None,
                       "active_load_options": stats.get("active_load_options", {}) if runtime else {},
                       "ssd_available": stats["ssd_available"],
                       "use_ssd": stats["ssd_active"] if runtime else False,
                       "ram_budget_gb": stats["ram_budget_gb"] if runtime else None})
        return result

    def start(self, port=1234):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ServerError("Port must be an integer between 1 and 65535")
        with self._control:
            if self.owner.closing.is_set():
                raise ServerError("LMengine is stopping", 503)
            if self.server is not None:
                if port != self.port:
                    raise ServerError("Stop the server before changing its port", 409)
                return
            try:
                server = ThreadingHTTPServer(("127.0.0.1", port), APIHandler)
            except OSError as error:
                raise ServerError(f"Cannot listen on port {port}. Choose another available port.", 409) from error
            try:
                engine = APIEngine(self.owner.directory, self.owner.native_backend, self.owner.ctx)
            except Exception:
                server.server_close()
                raise
            engine.settings = self.owner.settings
            engine.service = self
            server.engine, server.service = engine, self
            with self._state:
                self.port = server.server_port
                self.server, self.engine = server, engine
                self.model_status, self.model_id, self.error = "unloaded", None, None
                self.loaded_params = {}
            self.thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .1}, daemon=True)
            self.thread.start()

    def load(self, model_id, use_ssd=None, ram_budget_gb=None, params=None):
        if not isinstance(model_id, str) or model_id not in self.owner.library:
            raise ServerError("Select an available local model")
        model = self.owner.library[model_id]
        if not model.available:
            raise ServerError(model.reason or "This checkpoint is unavailable")
        existing_cfg = self.owner.settings.get_model_params("server", model_id)
        if params is not None:
            if not isinstance(params, dict):
                raise ServerError("Expected a JSON object for params")
            try:
                validated_params = validate_params(params, allow_none=True)
            except ValueError as error:
                raise ServerError(str(error)) from error
            candidate_cfg = dict(existing_cfg)
            for key, val in validated_params.items():
                if val is None:
                    candidate_cfg.pop(key, None)
                else:
                    candidate_cfg[key] = val
        else:
            candidate_cfg = existing_cfg
        effective_ssd = bool(candidate_cfg.get("use_ssd", False)) if use_ssd is None else use_ssd
        if type(effective_ssd) is not bool:
            raise ServerError("SSD offload must be a boolean")
        if (effective_ssd or candidate_cfg.get("use_ssd") is True) and not (model.ssd or {}).get("eligibleMoE"):
            raise ServerError("SSD offload requires a supported MoE GGUF model")
        effective_budget = (candidate_cfg.get("ram_budget_gb") if (ram_budget_gb is None and effective_ssd)
                            else ram_budget_gb)
        if effective_budget is not None and (type(effective_budget) not in (int, float) or
                not math.isfinite(effective_budget) or not 2 <= effective_budget <= 1024):
            raise ServerError("RAM budget must be between 2 and 1024 GiB")
        if params is not None:
            server_cfg = self.owner.settings.set_model_params("server", model_id, params, replace=False)
        else:
            server_cfg = existing_cfg
        _, _, _, extra_load = split_load_options(server_cfg, self.owner.ctx)
        select_load = {}
        if "context_length" in server_cfg:
            select_load["context_length"] = server_cfg["context_length"]
        select_load.update(extra_load)
        with self._control:
            engine = self.engine
            if self.server is None:
                raise ServerError("Start the local server first", 409)
            if not engine.lock.acquire(blocking=False):
                raise ServerError("The server model is busy. Finish the request or unload it first.", 409)
            with self._state:
                self._epoch += 1
                epoch = self._epoch
                self._cancel = cancelled = threading.Event()
                self.model_id, self.model_status, self.error = model.id, "loading", None
                self.loaded_params = dict(server_cfg)
                engine.library = dict(self.owner.library)

            def load_worker():
                error = None
                try:
                    # Call the regular loader only from this explicit action.
                    if select_load:
                        Engine.select(engine, model, use_ssd=effective_ssd,
                                      ram_budget_gb=effective_budget if effective_ssd else None,
                                      cancelled=cancelled.is_set, load_options=select_load)
                    else:
                        Engine.select(engine, model, use_ssd=effective_ssd,
                                      ram_budget_gb=effective_budget if effective_ssd else None,
                                      cancelled=cancelled.is_set)
                except Exception as exc:
                    engine.stop()
                    error = str(exc)
                finally:
                    with self._state:
                        if self._epoch == epoch:
                            self.model_status = "error" if error else "ready"
                            self.error = error
                    engine.lock.release()

            threading.Thread(target=load_worker, daemon=True, name="api-model-loader").start()

    def unload(self):
        with self._control:
            with self._state:
                self._epoch += 1
                self._cancel.set()
                self.model_status, self.model_id, self.error = "unloaded", None, None
                self.loaded_params = {}
                engine = self.engine
            if engine:
                engine.stop()  # Interrupt an active generation or model load.
                with engine.lock:
                    engine.stop()  # Catch a worker spawned during the first stop.

    def stop(self):
        with self._control:
            with self._state:
                server, engine = self.server, self.engine
                self.server = None  # Reject requests before interrupting the worker.
            self.unload()
            if server:
                server.shutdown()
                server.server_close()
                self.thread.join(timeout=2)
            if engine:
                engine.shutdown()
            with self._state:
                self.engine = None
