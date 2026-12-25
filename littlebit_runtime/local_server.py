"""An explicitly enabled, keyless, loopback OpenAI chat API."""
from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
import math
import threading
from urllib.parse import urlsplit
import uuid

from . import modes
from .parameters import GENERATION_KEYS, LOAD_KEYS, editor_params, request_defaults, validate_params
from .residency import LoadConflict
from .web import Handler, WorkerSlot, reject_json_constant


class ServerError(ValueError):
    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.status_code = status_code


class APISlot(WorkerSlot):
    """An explicit model load. Unloading permanently invalidates its queue."""

    def __init__(self, ctx, model, pool):
        super().__init__(ctx, pool)
        self.model = model
        self.model_status = "loading"
        self.load_id = None
        self.error = None
        self.loaded_params = {}

    def check_ready(self):
        worker = self.worker
        if self.model_status == "ready" and (worker is None or worker.process.poll() is not None):
            self.model_status = "error"
            self.error = "The model worker stopped. Load the model again."
        return self.model_status == "ready"


class APIHandler(Handler):
    _settings_scope = "server"

    def do_GET(self):
        if not self.loopback():
            return
        service = self.server.service
        route = urlsplit(self.path).path
        if route == "/health":
            return self.reply(200, service.health())
        if route == "/v1/models":
            return self.reply(200, {"object": "list", "data": [
                {"id": model.id, "object": "model", "created": 0, "owned_by": "lmengine"}
                for model in service.loaded_models()
            ]})
        self.reply(404, {"error": {"message": "Available endpoints: /v1/models and /v1/chat/completions"}})

    def handle_post(self):
        if self.path != "/v1/chat/completions":
            return self.reply(404, {"error": {"message": "Use /v1/chat/completions for text generation"}})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4 * 1024 * 1024:
                return self.reply(413, {"error": {"message": "Chat must fit within 4 MiB"}})
            body = json.loads(self.rfile.read(size), parse_constant=reject_json_constant)
            self.trace.received(body)
            if not isinstance(body, dict):
                raise ValueError("Expected a chat request")
            if "model" in body and not isinstance(body["model"], str):
                raise ValueError("model must be a string")
            slot, worker = self.server.service.resolve(body.get("model"), self.server)
            model = worker.model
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
                        isinstance(m, dict) and m.get("role") in ("system", "developer") for m in msgs):
                    body["messages"] = [{"role": "system", "content": sys_prompt}] + list(msgs)
                server_cfg = request_defaults(server_cfg, body)
                for key in GENERATION_KEYS - {"system_prompt"}:
                    if key not in server_cfg:
                        continue
                    if key == "max_input_tokens" and isinstance(body.get("max_input_tokens"), int) and not isinstance(body.get("max_input_tokens"), bool) and body["max_input_tokens"] > 0:
                        body["max_input_tokens"] = min(body["max_input_tokens"], server_cfg["max_input_tokens"])
                    elif key not in body or body[key] is None:
                        body[key] = server_cfg[key]
        except ServerError as error:
            return self.reply(error.status_code, {"error": {"message": str(error)}})
        except (ValueError, TypeError) as error:
            return self.reply(400, {"error": {"message": str(error)}})
        self.chat_request(body, target=slot, loaded_worker=worker)


class LocalServer:
    """Pin API leases independently of on-demand chat model switches."""
    max_models = 2

    def __init__(self, owner):
        self.owner = owner
        self.server = self.thread = self.engine = None
        self.port = 1234
        self._slots = {}
        self._control = threading.RLock()
        # Transitions between queued, running and unloading must be atomic.
        self._state = owner.scheduler.changed

    def slots(self):
        with self._state:
            return tuple(self._slots.values())

    def loaded_models(self):
        with self._state:
            if self.server is None:
                return []
            return [slot.model for slot in self._slots.values() if slot.check_ready()]

    def ready(self):
        return bool(self.loaded_models())

    def loaded_worker(self, model_id=None):
        with self._state:
            ready = self.loaded_models()
            if model_id is None and len(ready) == 1:
                model_id = ready[0].id
            return self._slots[model_id].worker if any(m.id == model_id for m in ready) else None

    def loaded_model(self, model_id=None):
        worker = self.loaded_worker(model_id)
        return worker.model if worker else None

    def resolve(self, model_id, listener):
        with self._state:
            if self.server is not listener:
                raise ServerError("The local server stopped.", 503)
            ready = self.loaded_models()
            if not ready:
                raise ServerError("No model is ready. Load one in the Local server panel.", 503)
            if model_id is None:
                if len(ready) != 1:
                    raise ServerError("Multiple models are ready. Specify a model ID from /v1/models.")
                model_id = ready[0].id
            slot = self._slots.get(model_id)
            if slot is None:
                raise ServerError("This model is not loaded. Use the ID from /v1/models.", 404)
            if not slot.check_ready():
                raise ServerError("This model is not ready.", 503)
            return slot, slot.worker

    def health(self):
        with self._state:
            if self.ready():
                state = "ready"
            elif any(s.model_status == "loading" for s in self._slots.values()):
                state = "loading"
            else:
                state = "error" if self._slots else "unloaded"
            # Keep chat model IDs private to the workspace.
            schedule = self.owner.scheduler.status()
            return {"status": "ok", "model_status": state, "scheduler": {
                "mode": schedule["mode"], "running": len(schedule["running"]),
                "waiting": len(schedule["waiting"]),
            }}

    def _chat_profiles(self):
        # The profile in RAM can differ from Chat's selection for its next turn.
        return {w.model.id: getattr(w, "profile", "off") for slot in self.owner.scheduler.chat
                if (w := slot.worker) and w.process.poll() is None and w.state in ("loading", "ready")}

    def status(self):
        self.owner.refresh_if_due()
        with self._state:
            running = self.server is not None
            slots = self.slots()
            rows = []
            for slot in slots:
                slot.check_ready()
                rows.append({"model_id": slot.model.id, "model_status": slot.model_status,
                             "load_id": slot.load_id if slot.model_status == "loading" else None,
                             "error": slot.error, "loaded_params": dict(slot.loaded_params)})
            result = {"running": running, "port": self.port,
                      "base_url": f"http://127.0.0.1:{self.port}/v1" if running else None,
                      "models": [model.describe() for model in self.owner.library.values()],
                      "chat_profiles": self._chat_profiles(),
                      "chat_models": [w.model.id for slot in self.owner.scheduler.chat
                                      if (w := slot.worker) and w.state == "ready" and w.process.poll() is None],
                      "workers": rows, "max_models": self.max_models,
                      "scheduler": self.owner.scheduler.status()}
        # Process memory probes can be slow. Never block dispatch on them.
        for row, slot in zip(rows, slots):
            stats = slot.worker_status()
            row.update(stats, use_ssd=stats["ssd_active"])
        # Keep the original single-model fields for existing clients.
        result.update(rows[-1] if rows else {
            "model_status": "unloaded", "model_id": None, "error": None, "loaded_params": {},
            "model_bytes": None, "rss_bytes": None, "default_ctx": self.owner.ctx, "active_ctx": None,
            "active_load_options": {}, "use_ssd": False, "ram_budget_gb": None,
        })
        result["ssd_available"] = self.owner.ssd_available()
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
            server.engine, server.service = self.owner, self
            with self._state:
                self.port = server.server_port
                self.server = server
            self.thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .1}, daemon=True)
            self.thread.start()

    def load(self, model_id, use_ssd=None, ram_budget_gb=None, params=None):
        model = self.owner.library.get(model_id) if isinstance(model_id, str) else None
        if model is None:
            raise ServerError("Select an available local model")
        if not model.available:
            raise ServerError(model.reason or "This checkpoint is unavailable")
        existing_cfg = self.owner.settings.get_model_params("server", model_id)
        if params is not None:
            if not isinstance(params, dict):
                raise ServerError("Expected a JSON object for params")
            try:
                validated_params = validate_params(editor_params(params), allow_none=True)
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
        # An unset preference can share a Chat cold start. An explicit Off
        # or any saved selection always wins. Never copy generation settings.
        if "optimization" not in candidate_cfg and not effective_ssd:
            profile = self._chat_profiles().get(model_id, "off")
            if profile != "off":
                candidate_cfg = {**candidate_cfg, "optimization": profile}
        try:
            modes.validate_load(model, candidate_cfg, effective_ssd)
        except ValueError as exc:
            raise ServerError(str(exc)) from exc
        effective_budget = (candidate_cfg.get("ram_budget_gb") if (ram_budget_gb is None and effective_ssd)
                            else ram_budget_gb)
        if effective_budget is not None and (type(effective_budget) not in (int, float) or
                not math.isfinite(effective_budget) or not 2 <= effective_budget <= 1024):
            raise ServerError("RAM budget must be between 2 and 1024 GiB")
        with self._control:
            with self._state:
                if self.server is None or self.owner.closing.is_set():
                    raise ServerError("Start the local server first", 409)
                if self.owner.library.get(model_id) != model:
                    raise ServerError("The selected model changed. Refresh the model list.", 409)
                slot = self._slots.get(model_id)
                if slot and (slot.lock.locked() or self.owner.scheduler.busy(slot)):
                    raise ServerError("This model is busy. Finish its requests or unload it first.", 409)
                if not slot and len(self._slots) >= self.max_models:
                    raise ServerError("Both model slots are in use. Unload a model first.", 409)
                if slot is None:
                    slot = APISlot(self.owner.ctx, model, self.owner.pool)
                budget = effective_budget if effective_ssd else None
                options = self.owner.load_options(model, candidate_cfg)
                try:
                    self.owner.pool.validate(slot, model, effective_ssd, budget, options)
                except LoadConflict as exc:
                    raise ServerError(str(exc), 409) from exc
                if params is not None:
                    self.owner.settings.set_model_params("server", model_id, params, replace=False)
                slot.lock.acquire()
                slot.model, slot.model_status, slot.error = model, "loading", None
                slot.load_id = uuid.uuid4().hex
                slot.loaded_params = candidate_cfg
                self._slots.pop(model_id, None)
                self._slots[model_id] = slot
                self.engine = slot  # Legacy handle for single-model callers.
                self.owner.scheduler.pinned.add(slot)

            def load_worker():
                error = None
                try:
                    slot.select(model, use_ssd=effective_ssd, ram_budget_gb=budget,
                                cancelled=slot.closing.is_set, load_options=options)
                except Exception as exc:
                    error = str(exc) or "Model load failed."
                    slot.stop()
                finally:
                    with self._state:
                        if not slot.closing.is_set():
                            slot.model_status = "error" if error else "ready"
                            slot.error = error
                        slot.lock.release()
                        self._state.notify_all()

            threading.Thread(target=load_worker, daemon=True, name="api-model-loader").start()

    def cancel_load(self, model_id, load_id):
        if not isinstance(model_id, str) or not isinstance(load_id, str) or not load_id:
            raise ServerError("Choose a pending model load.")
        self.unload(model_id, pending_id=load_id)

    def unload(self, model_id=None, *, pending_id=None):
        with self._control:
            with self._state:
                if pending_id is not None:
                    slot = self._slots.get(model_id)
                    if not slot or slot.model_status != "loading" or slot.load_id != pending_id:
                        raise ServerError("This load has already ended.", 409)
                if model_id is None:
                    removed = self.slots()
                    self._slots.clear()
                else:
                    if not isinstance(model_id, str) or model_id not in self._slots:
                        raise ServerError("Select a loaded model.", 404)
                    removed = (self._slots.pop(model_id),)
                for slot in removed:
                    slot.closing.set()
                    self.owner.scheduler.pinned.discard(slot)
                if self._slots:
                    self.engine = next(reversed(self._slots.values()))
                self._state.notify_all()
            for slot in removed:
                slot.close()

    def stop(self):
        with self._control:
            with self._state:
                server, self.server = self.server, None
            self.unload()
            if server:
                server.shutdown()
                server.server_close()
                self.thread.join(timeout=2)
            self.engine = None
