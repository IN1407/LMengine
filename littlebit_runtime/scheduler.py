"""Bounded request scheduling shared by web chat and the local API."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import threading
import time
from typing import TYPE_CHECKING

from .runtime_core import choose

if TYPE_CHECKING:
    from .web import WorkerSlot


class SchedulingError(Exception):
    def __init__(self, message, status=503):
        super().__init__(message)
        self.status = status


@dataclass(eq=False)
class _Request:
    model_id: str
    target: WorkerSlot | None  # API workers are pinned. Chat picks a slot at dispatch.
    tokens: int | None  # Unbounded requests need the entire context.

    def describe(self):
        return {"model": self.model_id, "scope": "server" if self.target else "chat"}


class Scheduler:
    """Dispatch the oldest runnable request without switching a busy worker."""

    max_active_workers = 2
    max_waiting = 16
    wait_timeout = 300

    def __init__(self, primary, secondary):
        self.chat = (primary, secondary)
        self.changed = threading.Condition()
        self.pinned = set()
        self.running = {}  # WorkerSlot -> requests sharing one generation lock
        self.waiting = deque()

    def multi_model(self):
        with self.changed:
            ids = {batch[0].model_id for batch in self.running.values()}
            for slot in (*self.chat, *self.pinned):
                worker = slot.worker
                if (
                    slot not in self.running
                    and worker is not None
                    and worker.state == "ready"
                    and worker.process.poll() is None
                ):
                    ids.add(worker.model.id)
            return len(ids) >= 2

    def _next(self):
        # Multiple logical slots can own the same process. Reserve capacity
        # once per physical model and maintain one FIFO across Chat and API.
        groups = {}
        workers = {}
        for slot, batch in self.running.items():
            model_id = batch[0].model_id
            groups.setdefault(model_id, []).extend(batch)
            worker = slot.worker
            if worker and worker.model.id == model_id:
                workers[model_id] = worker
        # The native chooser reserves its first two indices for unpinned chat.
        # Resolve chat destinations here so all requests use the same budget.
        state = [("", 0), ("", 0)]
        indices = {}
        for model_id, batch in groups.items():
            worker = workers.get(model_id)
            free = 0
            if worker and worker.state == "ready" and len(batch) < getattr(worker, "parallel", 1):
                if getattr(worker, "independent_contexts", False) is True:
                    free = 1
                else:
                    free = max(0, worker.ctx - sum(r.tokens or worker.ctx for r in batch))
            indices[model_id] = len(state)
            state.append((model_id, free))
        pending, queue = [], []
        chat = next((s for s in self.chat if s not in self.running), None)
        for request in self.waiting:
            slot = request.target or chat
            if slot is None or slot.closing.is_set():
                continue
            key = request.model_id
            if key not in indices:
                indices[key] = len(state)
                state.append(("", 0))
            independent = getattr(workers.get(key), "independent_contexts", False) is True
            queue.append((key, indices[key], 1 if independent else request.tokens or 0))
            pending.append((request, slot))
        selection = choose(queue, state, self.max_active_workers)
        return pending[selection[0]] if selection is not None else (None, None)

    def _acquire(self, request, disconnected):
        deadline = time.monotonic() + self.wait_timeout
        with self.changed:
            self.waiting.append(request)
            try:
                while True:
                    if self.chat[0].closing.is_set() or (request.target and request.target.closing.is_set()):
                        raise SchedulingError("The model was unloaded or the server is stopping.")
                    if disconnected():
                        raise SchedulingError("Request cancelled.")
                    head, slot = self._next()
                    if head is request:
                        if slot not in self.running:
                            if not slot.lock.acquire(blocking=False):
                                raise SchedulingError("The model is being reloaded. Try again shortly.", 409)
                            self.running[slot] = []
                        self.running[slot].append(request)
                        return slot
                    if len(self.waiting) > self.max_waiting:
                        raise SchedulingError("The inference queue is full. Try again shortly.", 429)
                    if time.monotonic() >= deadline:
                        raise SchedulingError("Timed out waiting for a model worker.")
                    self.changed.wait(0.2)
            finally:
                self.waiting.remove(request)
                self.changed.notify_all()

    @contextmanager
    def schedule(self, model_id, disconnected, *, target=None, tokens=None):
        request = _Request(model_id, target, tokens)
        slot = self._acquire(request, disconnected)
        try:
            yield slot
        finally:
            try:
                if slot is self.chat[1]:
                    slot.stop()  # Keep only the primary warm once overlap ends.
            finally:
                with self.changed:
                    self.running[slot].remove(request)
                    if not self.running[slot]:
                        del self.running[slot]
                        slot.lock.release()
                    self.changed.notify_all()

    def busy(self, slot):
        with self.changed:
            return slot in self.running or any(r.target is slot for r in self.waiting)

    def status(self):
        with self.changed:
            return {
                "mode": "multi" if self.multi_model() else "single",
                "max_active_workers": self.max_active_workers,
                "max_waiting": self.max_waiting,
                "running": [r.describe() for batch in self.running.values() for r in batch],
                "waiting": [r.describe() for r in self.waiting],
            }
