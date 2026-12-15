"""Exercise the actual local HTTP gateway with an installed model. No settings or weights are written."""

from __future__ import annotations

import argparse
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from littlebit_runtime.web import Engine, Handler


def request(port, model, mode, stream, tokens):
    body = {
        "model": model,
        "max_tokens": tokens,
        "max_input_tokens": 160,
        "temperature": 0,
        "inference_mode": mode,
        "loop_passes": 2,
        "latent_steps": 1,
        "include_raw": True,
        "stream": stream,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": "Name one color of the sky."}],
    }
    conn = HTTPConnection("127.0.0.1", port, timeout=240)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(res.read()[:1000])
        if not stream:
            answer = json.loads(res.read())
            text = answer["choices"][0]["message"].get("content") or ""
        else:
            text, answer, finished = "", {}, False
            for line in res:
                if not line.startswith(b"data:"):
                    continue
                if line[5:].strip() == b"[DONE]":
                    finished = True
                    break
                part = json.loads(line[5:])
                if "error" in part:
                    raise RuntimeError(part["error"])
                if part.get("choices"):
                    text += part["choices"][0]["delta"].get("content") or ""
                for key in ("inference", "raw", "usage", "timings"):
                    if part.get(key):
                        answer[key] = part[key]
            assert finished, "Incomplete stream"
    finally:
        conn.close()
    if mode != "off":
        assert answer["inference"] == {
            "mode": mode,
            "passes": 2 if mode in ("loop", "both") else 1,
            "latent_steps": 1 if mode in ("coconut", "both") else 0,
            "experimental": True,
        }
    trace = answer["raw"]["response_token_ids"]
    assert trace and len(trace) == answer["usage"]["completion_tokens"]
    return text, trace, answer.get("inference"), answer.get("timings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--backend", choices=("cpu", "metal", "cuda"), default="cpu")
    parser.add_argument("--directory", type=Path, default=ROOT / "models")
    parser.add_argument("--modes", nargs="+", default=["both"], choices=("off", "loop", "coconut", "both"))
    parser.add_argument("--tokens", type=int, default=8)
    args = parser.parse_args()
    engine = Engine(args.directory, args.backend, 512)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as gateway:
        gateway.engine = engine
        thread = threading.Thread(target=gateway.serve_forever, daemon=True)
        thread.start()
        try:
            for model in args.models:
                for mode in args.modes:
                    stream = request(gateway.server_port, model, mode, True, args.tokens)
                    single = request(gateway.server_port, model, mode, False, args.tokens)
                    assert stream[:3] == single[:3], (stream[:3], single[:3])
                    print(
                        json.dumps(
                            dict(
                                model=model,
                                backend=args.backend,
                                text=stream[0],
                                ids=stream[1],
                                inference=stream[2],
                                timings=stream[3],
                            ),
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
        finally:
            engine.shutdown()
            gateway.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
