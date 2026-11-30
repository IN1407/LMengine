"""An explicitly enabled, keyless, loopback OpenAI chat API."""
from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
import math
import threading
from urllib.parse import urlsplit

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
            # Placement belongs to the panel, not to external API clients.
            body["use_ssd"] = worker.use_ssd
            body["ram_budget_gb"] = worker.ram_budget_gb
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
                      "models": [model.describe() for model in self.owner.library.values()]}
        stats = (runtime or self.owner).status()
        result.update({"model_bytes": stats["model_bytes"] if runtime else None,
                       "rss_bytes": stats["rss_bytes"] if runtime else None,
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
            engine.service = self
            server.engine, server.service = engine, self
            with self._state:
                self.port = server.server_port
                self.server, self.engine = server, engine
                self.model_status, self.model_id, self.error = "unloaded", None, None
            self.thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .1}, daemon=True)
            self.thread.start()

    def load(self, model_id, use_ssd=False, ram_budget_gb=None):
        if not isinstance(model_id, str) or model_id not in self.owner.library:
            raise ServerError("Select an available local model")
        model = self.owner.library[model_id]
        if not model.available:
            raise ServerError(model.reason or "This checkpoint is unavailable")
        if type(use_ssd) is not bool:
            raise ServerError("SSD offload must be a boolean")
        if use_ssd and not (model.ssd or {}).get("eligibleMoE"):
            raise ServerError("SSD offload requires a supported MoE GGUF model")
        if ram_budget_gb is not None and (type(ram_budget_gb) not in (int, float) or
                not math.isfinite(ram_budget_gb) or not 2 <= ram_budget_gb <= 1024):
            raise ServerError("RAM budget must be between 2 and 1024 GiB")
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
                engine.library = dict(self.owner.library)

            def load_worker():
                error = None
                try:
                    # Call the regular loader only from this explicit action.
                    Engine.select(engine, model, use_ssd=use_ssd,
                                  ram_budget_gb=ram_budget_gb if use_ssd else None,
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
