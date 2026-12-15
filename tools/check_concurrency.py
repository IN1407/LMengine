"""Exercise real multi-model scheduling on a temporary API using two local GGUFs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from littlebit_runtime.web import Engine


def stream(port, model, tokens, *, cancel=None, started=None, prompt="Count to 100 in words."):
    conn = HTTPConnection("127.0.0.1", port, timeout=90)
    response = None
    data = {}
    try:
        request = dict(
            model=model,
            max_tokens=tokens,
            max_input_tokens=112,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            stream_options={"include_usage": True},
            include_raw=True,
        )
        conn.request(
            "POST", "/v1/chat/completions", json.dumps(request), {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.read()[:1024])
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                assert data.get("raw", {}).get("response_token_ids"), data
                return data
            event = json.loads(line[5:])
            if "error" in event:
                raise RuntimeError(event["error"])
            for key in ("optimization", "raw", "usage", "inference"):
                if event.get(key):
                    data[key] = event[key]
            if started is not None:
                started.set()
            if cancel is not None and cancel.is_set():
                return None
        raise RuntimeError("Stream ended before [DONE]")
    finally:
        if response:
            response.close()
        conn.close()


def wait_for(check, timeout=30):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if check():
            return
        time.sleep(0.004)
    raise RuntimeError("Timed out waiting for worker or scheduler state")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path, help="A local Llama/Qwen/GPT-2 GGUF, e.g. SmolLM2")
    parser.add_argument("secondary", type=Path, help="A different local GGUF, e.g. tiny1m")
    parser.add_argument("--backend", default="cpu", choices=("cpu", "metal", "cuda"))
    args = parser.parse_args()
    files = [p.resolve(strict=True) for p in (args.primary, args.secondary)]
    with tempfile.TemporaryDirectory() as tmp:
        owner = Engine(Path(tmp), args.backend, 1024)
        try:
            for folder in sorted({p.parent for p in files}, key=lambda p: len(p.parts)):
                owner.folder_status({"action": "add", "path": str(folder)})
            a, b = [next(k for k, m in owner.library.items() if m.path == p) for p in files]
            assert a != b
            api = owner.get_local_api()
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            api.start(port)
            api.load(a, params={"inference_mode": "both", "loop_passes": 2, "latent_steps": 1})
            api.load(b, params={"optimization": "repeat", "context_length": 256})
            wait_for(lambda: len(api.loaded_models()) == 2, timeout=90)
            status = owner.scheduler.status
            assert status()["mode"] == "multi"
            print("Two independent models ready", flush=True)
            before = stream(port, a, 5)
            assert before["inference"]["mode"] == "both"
            started, cancel = threading.Event(), threading.Event()
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(stream, port, a, 512, started=started, cancel=cancel)
                assert started.wait(30)
                other = pool.submit(
                    stream, port, b, 96, prompt="Repeat this exactly.\n" + "red blue green\n" * 5
                )
                wait_for(lambda: len(status()["running"]) == 2)
                cancel.set()
                assert first.result(timeout=10) is None
                complete = other.result(timeout=30)
                assert complete["optimization"]["method"] == "ngram-mod"
                print("Cancelled one stream. Other model completed.", complete["optimization"], flush=True)
            wait_for(lambda: not status()["running"])
            after = stream(port, a, 5)
            assert before["raw"]["response_token_ids"] == after["raw"]["response_token_ids"]
            api.load(a, params={"inference_mode": "off", "optimization": "repeat"})
            wait_for(lambda: len(api.loaded_models()) == 2, timeout=90)
            # The bounded requests share one physical worker, separate sequence caches.
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = [
                    pool.submit(stream, port, a, 96, prompt=prompt)
                    for prompt in ("List 100 fruits.", "Repeat this list exactly.\n" + "red blue green\n" * 7)
                ]
                wait_for(lambda: len(status()["running"]) == 2)
                assert all(r.result(timeout=60)["optimization"]["method"] == "ngram-mod" for r in results)
            wait_for(lambda: not status()["running"])
            api.unload(b)
            assert status()["mode"] == "single"
            assert stream(port, a, 5)["usage"]["completion_tokens"] > 0
            print(
                "After cancellation, repeatability, native batching, unload and single-model recovery passed."
            )
        finally:
            owner.shutdown()


if __name__ == "__main__":
    main()
