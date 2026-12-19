"""Workspace-only inference activity. Persist timing metadata, never message bodies."""

from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import uuid


def timestamp(when=None):
    return datetime.fromtimestamp(when if when is not None else time.time(), timezone.utc).isoformat(
        timespec="milliseconds"
    )


class RequestLog:
    def __init__(self, path, *, limit=5 * 1024 * 1024, raw_limit=256 * 1024):
        self.path = Path(path)
        self.limit = limit
        self.raw_limit = raw_limit
        self.lock = threading.Lock()
        self.active = {}
        self.history = deque(maxlen=100)
        self.raw = deque(maxlen=24)
        self.error = None
        try:
            if self.path.is_file() and not self.path.is_symlink():
                with self.path.open("rb") as src:
                    src.seek(max(0, self.path.stat().st_size - min(self.limit, 512 * 1024)))
                    for line in deque(src, maxlen=self.history.maxlen):
                        try:
                            row = json.loads(line)
                        except (ValueError, RecursionError):
                            continue
                        if isinstance(row, dict) and isinstance(row.get("id"), str) and "received" in row:
                            self.history.append(row)
        except OSError as exc:
            self.error = str(exc)

    def start(self, scope):
        trace = RequestTrace(self, scope)
        with self.lock:
            self.active[trace.row["id"]] = trace
        return trace

    def snapshot(self):
        with self.lock:
            available = {trace.row["id"] for trace in self.raw} | self.active.keys()
            rows = [*self.history, *(t.row for t in self.active.values())]
            return {
                "path": str(self.path),
                "limit": self.limit,
                "error": self.error,
                "entries": [dict(row, raw_available=row["id"] in available) for row in rows],
            }

    def detail(self, ident):
        with self.lock:
            trace = self.active.get(ident) or next((t for t in self.raw if t.row["id"] == ident), None)
            if trace is None:
                return None
            return {
                "request": trace.request,
                "response": trace.response.decode("utf-8", "replace"),
                "truncated": trace.truncated,
            }

    def _append(self, row):
        line = json.dumps(row, ensure_ascii=True, separators=(",", ":")).encode() + b"\n"
        if len(line) > self.limit:
            raise OSError("Request metadata exceeds log capacity")
        if self.path.is_symlink() or (self.path.exists() and not self.path.is_file()):
            raise OSError("Expected a regular log file")
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(self.path, flags, 0o600), "ab") as dest:
            if os.fstat(dest.fileno()).st_size + len(line) <= self.limit:
                dest.write(line)
                return
        # Compact only on overflow. Keep complete recent records and replace
        # atomically, so even an interrupted trim leaves a readable log.
        with self.path.open("rb") as src:
            # Trim in batches to avoid rewriting the entire file on every append.
            keep = min(self.limit - len(line), self.limit * 9 // 10)
            src.seek(max(0, self.path.stat().st_size - keep))
            if src.tell():
                src.readline()
            tail = src.read(self.limit)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as temp:
            try:
                temp.write(tail + line)
                temp.close()
                os.replace(temp.name, self.path)
            finally:
                Path(temp.name).unlink(missing_ok=True)

    def finish(self, trace):
        with self.lock:
            row = trace.row
            self.active.pop(row["id"], None)
            self.history.append(row)
            self.raw.append(trace)
            try:
                self._append({k: v for k, v in row.items() if k != "preview"})
                self.error = None
            except OSError as exc:
                self.error = str(exc)


class RequestTrace:
    def __init__(self, log, scope):
        self.log = log
        self.start = time.monotonic()
        self.row = {
            "id": uuid.uuid4().hex[:12],
            "scope": scope,
            "requested": None,
            "model": None,
            "received": timestamp(),
            "first": None,
            "ended": None,
            "state": "queued",
        }
        self.request = ""
        self.response = bytearray()
        self.truncated = False

    def received(self, body):
        if not isinstance(body, dict):
            return
        raw = json.dumps(body, ensure_ascii=True, indent=2)
        with self.log.lock:
            self.request = raw[: self.log.raw_limit]
            self.truncated = len(raw) > self.log.raw_limit
            if isinstance(body.get("model"), str):
                self.row["requested"] = body["model"][:512]
            self.row["stream"] = body.get("stream") is True

    def dispatch(self, model):
        with self.log.lock:
            self.row.update(model=model, state="processing")

    def output(self, data, *, streamed=False, status=200):
        now = time.time()
        packet = data[5:].strip() if streamed else data
        try:
            event = json.loads(packet)
        except (ValueError, RecursionError):
            event = {}
        if not isinstance(event, dict):
            event = {}
        choices = event.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        message = choice.get("delta" if streamed else "message")
        message = message if isinstance(message, dict) else {}
        text = message.get("content")
        with self.log.lock:
            row = self.row
            available = self.log.raw_limit - len(self.response)
            self.response.extend(data[:available])
            self.truncated |= len(data) > available
            if status >= 400 or event.get("error"):
                row.update(state="error", status=status)
            if (
                message.get("reasoning_content")
                or text
                or message.get("tool_calls")
                or message.get("reasoning")
            ):
                if not row["first"]:
                    timings = event.get("timings")
                    first = timings.get("first_output_unix_ms") if isinstance(timings, dict) else None
                    decode_ms = timings.get("predicted_ms") if isinstance(timings, dict) else None
                    elapsed = time.monotonic() - self.start
                    if (
                        not streamed
                        and type(first) is int
                        and (now - elapsed - 0.002) * 1000 <= first <= now * 1000
                    ):
                        row["first"] = timestamp(first / 1000)
                    elif not streamed and type(decode_ms) in (int, float) and 0 < decode_ms <= elapsed * 1000:
                        row["first"] = timestamp(now - decode_ms / 1000)
                        row["first_estimated"] = True
                    else:
                        row["first"] = timestamp(now)
                        if not streamed:
                            row["first_observed"] = True
                    row["state"] = "responding"
                if isinstance(text, str) and len(row.get("preview", "")) < 400:
                    row["preview"] = (row.get("preview", "") + text)[:400]
            if isinstance(choice.get("finish_reason"), str):
                row["finish_reason"] = choice["finish_reason"][:48]
            usage = event.get("usage")
            if isinstance(usage, dict) and type(usage.get("completion_tokens")) is int:
                row["tokens"] = usage["completion_tokens"]

    def finish(self, status):
        with self.log.lock:
            if self.row["state"] == "error" or (status and status >= 400):
                state = "error"
            else:
                state = "done" if status else "cancelled"
            self.row.update(
                state=state,
                status=status,
                ended=timestamp(),
                duration_ms=round((time.monotonic() - self.start) * 1000),
            )
        self.log.finish(self)
