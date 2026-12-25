"""One process per resident model, with a lease for each chat or API slot."""

import threading

from . import apple, modes
from .parameters import split_load_options


class LoadConflict(ValueError):
    pass


class _Resident:
    def __init__(self, worker, options, ctx):
        self.worker = worker
        self.options = options
        self.capacity = ctx
        self.owners = set()
        self.loaded = threading.Event()
        self.cancel = threading.Event()
        self.error = None

    def load(self):
        try:
            self.worker.ready(cancelled=self.cancel.is_set)
        except Exception as exc:
            self.error = str(exc) or "Model load failed"
        finally:
            self.loaded.set()


class WorkerPool:
    def __init__(self):
        self._lock = threading.RLock()
        self._models = {}
        self._training = False

    def reserve_training(self):
        """Never load a second copy alongside a resident chat or API model."""
        with self._lock:
            if self._models or self._training:
                raise LoadConflict("Eject loaded chat models and unload Local server models before retraining.")
            self._training = True

    def finish_training(self):
        with self._lock:
            self._training = False

    def release(self, slot):
        with self._lock:
            entry = slot.resident
            if entry is None:
                return
            slot.worker = slot.resident = slot.session_ctx = None
            entry.owners.remove(slot)
            if not entry.owners:
                entry.cancel.set()
                if self._models.get(entry.worker.model.id) is entry:
                    del self._models[entry.worker.model.id]
                entry.worker.stop()

    def _match(self, slot, model, use_ssd, budget, load_options, capacity):
        """Resolve compatible settings under the pool lock, without changing any leases."""
        if self._training:
            raise LoadConflict("Finish or cancel retraining before loading a model.")
        ctx, _, _, options = split_load_options(load_options, slot.ctx)
        if options:
            modes.validate_load(model, {**options, "context_length": ctx}, use_ssd)
        if options.get("optimization") == "off":
            options.pop("optimization")
        dynamic = model.backend == "mlx" and capacity
        if dynamic:
            if capacity < model.native_context and ctx > capacity and "context_length" in (load_options or {}):
                raise ValueError(f"Reduce context length to {capacity:,} tokens or less for this Apple profile.")
            ctx = min(ctx, capacity)
        entry = self._models.get(model.id)
        if entry and entry.worker.process.poll() is not None:
            entry = None
        if entry and entry.error:
            raise LoadConflict("The previous model load failed and is being released. Try again shortly.")
        if entry:
            worker = entry.worker
            if not dynamic and "context_length" not in (load_options or {}) and entry.owners - {slot}:
                ctx = entry.capacity
            compatible = (
                worker.model == model
                and entry.options == options
                and worker.use_ssd == use_ssd
                and worker.ram_budget_gb == budget
                and ctx <= entry.capacity
            )
            if not compatible and entry.owners - {slot}:
                raise LoadConflict(
                    "This model is already resident with different load settings. "
                    "Match the settings or release it in the other panel first."
                )
            if not compatible:
                entry = None
        return entry, ctx, capacity if dynamic else ctx, options

    def validate(self, slot, model, use_ssd, budget, load_options):
        capacity = apple.capacity(model, load_options)
        with self._lock:
            self._match(slot, model, use_ssd, budget, load_options, capacity)

    def acquire(self, slot, factory, model, use_ssd, budget, load_options, cancelled):
        capacity = apple.capacity(model, load_options)
        with self._lock:
            if slot.closing.is_set():
                raise ValueError("The local server is stopping")
            entry, ctx, capacity, options = self._match(slot, model, use_ssd, budget, load_options, capacity)
            if slot.resident is not entry:
                self.release(slot)
            if entry is None:
                # MLX allocates KV state on demand. A session can use a lower limit.
                kwargs = {"load_options": options} if options else {}
                worker = factory(model, capacity, use_ssd=use_ssd, ram_budget_gb=budget, **kwargs)
                entry = self._models[model.id] = _Resident(worker, options, capacity)
                threading.Thread(target=entry.load, daemon=True, name="model-readiness").start()
            entry.owners.add(slot)
            slot.resident, slot.worker, slot.session_ctx = entry, entry.worker, ctx

        # No socket polling under the pool lock. One cancelled waiter must not
        # cancel a shared cold start while another panel still needs the model.
        try:
            while True:
                if slot.closing.is_set() or (cancelled and cancelled()):
                    raise ValueError("Request cancelled while loading the model")
                if entry.loaded.wait(0.05):
                    break
            if entry.error:
                raise ValueError(entry.error)
            return entry.worker
        except Exception:
            self.release(slot)
            raise
