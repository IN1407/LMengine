"""Local CPU/CUDA serving for architecture reference implementations."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading
import time


def load(path, device="cpu", *, architecture=None, trust_pickle=False, trust_remote_code=False):
    """Dispatch only to explicit, implemented architecture adapters."""
    path = Path(path).resolve()
    config = json.loads((path / "config.json").read_text()) if path.is_dir() and (path / "config.json").is_file() else {}
    kind = architecture or config.get("model_type")
    if architecture is None and "based.models." in json.dumps(config.get("mixer", {})):
        kind = "based"
    if kind == "transformers":
        from . import transformers_backend as backend
        model, config = backend.load_model(path, device=device)
    elif kind in {"recurrent_gemma", "zamba2", "xlstm", "blt"}:
        from . import research_models as backend
        model, config = backend.load_model(path, device=device)
    elif kind == "ouro":
        from . import latent_models as backend
        model, config = backend.load_model(path, device=device, trust_remote_code=trust_remote_code)
    elif kind in {"based", "hgrn2", "yoco", "megalodon"}:
        import importlib
        backend = importlib.import_module("littlebit_runtime." + kind + "_backend")
        model, config = backend.load_model(path, device=device)
    else:
        from . import official_models as backend
        model, config = backend.load_model(path, device=device, architecture=kind, trust_pickle=trust_pickle)
    return model, config, backend


def encode_messages(tokenizer, messages):
    if getattr(tokenizer, "chat_template", None):
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    else:
        # Base research checkpoints generally have no instruction template.
        text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        ids = tokenizer.encode(text, add_special_tokens=True)
    return ids


def _validate_sampling(max_tokens, temperature, top_p):
    if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
        raise ValueError("max_tokens must be an integer between 1 and 4096")
    try:
        valid = (type(temperature) in (int, float) and type(top_p) in (int, float)
                 and math.isfinite(temperature) and temperature >= 0
                 and math.isfinite(top_p) and 0 < top_p <= 1)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("temperature must be nonnegative and 0 < top_p <= 1")


def stream_tokens(model, backend, input_ids, *, max_tokens=128, temperature=0., top_p=1., eos_token_ids=()):
    """Sample using a fresh sequence state on each invocation."""
    import torch
    _validate_sampling(max_tokens, temperature, top_p)
    with torch.inference_mode():
        scores, state = backend.forward_tokens(model, input_ids, state=None)
        for step in range(max_tokens):
            logits = scores[:, -1, :].float()
            if torch.isnan(logits).any() or torch.isposinf(logits).any() or not torch.isfinite(logits).any(dim=-1).all():
                raise ValueError("Model returned invalid token scores")
            if temperature == 0:
                token = logits.argmax(-1, keepdim=True)
            else:
                probs = torch.softmax(logits / temperature, -1)
                if top_p < 1:
                    ordered, indices = probs.sort(descending=True)
                    exclude = ordered.cumsum(-1) - ordered >= top_p
                    ordered = ordered.masked_fill(exclude, 0)
                    selected = torch.multinomial(ordered, 1)
                    token = indices.gather(-1, selected)
                else:
                    token = torch.multinomial(probs, 1)
            ident = int(token.item())
            yield ident
            if ident in eos_token_ids:
                break
            if step + 1 < max_tokens:
                scores, state = backend.forward_tokens(model, token, state=state)


class ReferenceEngine:
    def __init__(self, model, backend, tokenizer, name, ctx=4096):
        self.model, self.backend, self.tokenizer, self.name, self.ctx = model, backend, tokenizer, name, ctx
        self.lock = threading.Lock()

    def reply(self, body):
        import torch
        if body.get("model", self.name) != self.name:
            raise ValueError(f"Available model: {self.name}")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) and
                m.get("role") in {"user", "assistant", "system"} and isinstance(m.get("content"), str) for m in messages):
            raise ValueError("Expected text chat messages")
        max_tokens = body.get("max_tokens", 512)
        temperature, top_p = body.get("temperature", 0.), body.get("top_p", 1.)
        _validate_sampling(max_tokens, temperature, top_p)
        ids = encode_messages(self.tokenizer, messages)
        if not ids or len(ids) + max_tokens > self.ctx:
            raise ValueError(f"Prompt plus reply exceeds the {self.ctx}-position context limit")
        tokens = torch.tensor([ids], dtype=torch.long, device=next(self.model.parameters()).device)
        eos = getattr(self.tokenizer, "eos_token_id", None)
        eos_ids = () if eos is None else (eos,) if isinstance(eos, int) else tuple(eos)
        generated, emitted, text, start, first = [], "", "", time.perf_counter(), None
        finish = "length"
        for ident in stream_tokens(self.model, self.backend, tokens, max_tokens=max_tokens,
                temperature=temperature, top_p=top_p, eos_token_ids=eos_ids):
            now = time.perf_counter()
            first = first or now
            generated.append(ident)
            if ident in eos_ids:
                finish = "stop"
            text = self.tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            # Tokenizers can hold an incomplete UTF-8 byte sequence at the tail.
            stable_text = text.rstrip("\ufffd")
            if not stable_text.startswith(emitted):
                raise ValueError("Tokenizer changed an already streamed prefix")
            delta = stable_text[len(emitted):]
            emitted = stable_text
            if delta:
                yield {"choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}]}
        # A truncated byte sequence cannot be completed after generation ends;
        # preserve the tokenizer's replacement character in the final output.
        if text.startswith(emitted) and text != emitted:
            yield {"choices": [{"index": 0, "delta": {"content": text[len(emitted):]}, "finish_reason": None}]}
        elapsed = time.perf_counter() - start
        usage = {"prompt_tokens": len(ids), "completion_tokens": len(generated), "total_tokens": len(ids) + len(generated)}
        yield {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage,
               "timings": {"prompt_n": len(ids), "predicted_n": len(generated),
                           "predicted_per_second": max(0, len(generated) - 1) / max(1e-9, time.perf_counter() - (first or start)),
                           "total_ms": elapsed * 1000}}


class ReferenceHandler(BaseHTTPRequestHandler):
    def json_reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self.json_reply(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self.json_reply(200, {"object": "list", "data": [{"id": self.server.engine.name, "object": "model"}]})
        else:
            self.json_reply(404, {"error": {"message": "Unknown path"}})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.json_reply(404, {"error": {"message": "Unknown path"}})
        started = False
        locked = self.server.engine.lock.acquire(blocking=False)
        if not locked:
            return self.json_reply(409, {"error": {"message": "Another reply is in progress"}})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4 * 1024 * 1024:
                raise ValueError("Expected a request of at most 4 MiB")
            body = json.loads(self.rfile.read(size), parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Invalid number: " + value)))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            stream = body.get("stream", False)
            if not isinstance(stream, bool):
                raise ValueError("stream must be a boolean")
            content, usage = "", None
            for chunk in self.server.engine.reply(body):
                if stream:
                    if not started:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        started = True
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    self.wfile.flush()
                else:
                    content += chunk["choices"][0]["delta"].get("content", "")
                    usage = chunk.get("usage", usage)
                    finish = chunk["choices"][0]["finish_reason"]
            if stream:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                self.json_reply(200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                                  "finish_reason": finish}], "usage": usage})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, TypeError, KeyError, RuntimeError) as error:
            if started:
                try:
                    self.wfile.write(b"data: " + json.dumps({"error": {"message": str(error)}}).encode() + b"\n\n")
                    self.wfile.flush()
                except OSError:
                    pass
            else:
                self.json_reply(400, {"error": {"message": str(error)}})
        finally:
            self.server.engine.lock.release()


def main(argv, *, serve=False):
    parser = argparse.ArgumentParser(prog="LMengine reference-" + ("server" if serve else "run"), description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--architecture")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--trust-pickle", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--ctx-size", type=int, default=4096)
    if serve:
        parser.add_argument("--host", choices=("127.0.0.1",), default="127.0.0.1")
        parser.add_argument("--port", type=int, default=8083)
        parser.add_argument("--alias")
    else:
        parser.add_argument("--prompt", required=True)
        parser.add_argument("--max-tokens", type=int, default=128)
        parser.add_argument("--temperature", type=float, default=0.)
    args = parser.parse_args(argv)
    import torch
    from transformers import AutoTokenizer
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable to this PyTorch installation")
    if args.ctx_size < 1:
        parser.error("ctx-size must be positive")
    model, _, backend = load(args.model, args.device, architecture=args.architecture,
                            trust_pickle=args.trust_pickle, trust_remote_code=args.trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer or args.model), local_files_only=True,
                                             trust_remote_code=args.trust_remote_code)
    arrays = {id(tensor): tensor for tensor in list(model.parameters()) + list(model.buffers())}
    print(f"littlebit_model_bytes={sum(t.numel() * t.element_size() for t in arrays.values())}", file=sys.stderr, flush=True)
    if not serve:
        ids = tokenizer.encode(args.prompt, return_tensors="pt").to(args.device)
        if ids.shape[1] + args.max_tokens > args.ctx_size:
            parser.error("Prompt and generated tokens exceed ctx-size")
        generated = []
        for ident in stream_tokens(model, backend, ids, max_tokens=args.max_tokens, temperature=args.temperature,
                                  eos_token_ids=(tokenizer.eos_token_id,) if tokenizer.eos_token_id is not None else ()):
            generated.append(ident)
        print(tokenizer.decode(generated, skip_special_tokens=True))
        return
    engine = ReferenceEngine(model, backend, tokenizer, args.alias or args.model.name, args.ctx_size)
    with ThreadingHTTPServer((args.host, args.port), ReferenceHandler) as server:
        server.engine = engine
        print(f"Reference server: http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
