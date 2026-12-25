"""Local CPU/CUDA serving for architecture reference implementations."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import select
import socket
import sys
import threading
import time
import uuid

from . import tool_calls
from .chat_format import ReplyDecoder, default_template, template_names
from .modes import InferencePlan, RecurrentTransformer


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


def encode_messages(tokenizer, messages, *, chat_template_kwargs=None, tools=None):
    if getattr(tokenizer, "chat_template", None):
        from jinja2 import TemplateError
        try:
            kwargs = dict(chat_template_kwargs) if isinstance(chat_template_kwargs, dict) else {}
            if tools:
                kwargs["tools"] = tools
            ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=False, **kwargs
            )
        except TemplateError as error:
            raise ValueError(f"The model's chat template rejected these messages: {error}") from error
    else:
        # Base research checkpoints generally have no instruction template.
        text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        ids = tokenizer.encode(text, add_special_tokens=True)
    return ids


def _validate_sampling(max_tokens, temperature, top_p, *, top_k=0, min_p=0.,
                       repeat_penalty=1., repeat_last_n=64,
                       presence_penalty=0., frequency_penalty=0., seed=None):
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    try:
        valid = (type(temperature) in (int, float) and type(top_p) in (int, float)
                 and math.isfinite(temperature) and temperature >= 0
                 and math.isfinite(top_p) and 0 < top_p <= 1)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("temperature must be nonnegative and 0 < top_p <= 1")
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")
    if type(min_p) not in (int, float) or not math.isfinite(min_p) or not 0 <= min_p <= 1:
        raise ValueError("min_p must be between 0 and 1")
    if type(repeat_penalty) not in (int, float) or not math.isfinite(repeat_penalty) or repeat_penalty < 0:
        raise ValueError("repeat_penalty must be a finite nonnegative number")
    if type(repeat_last_n) is not int or repeat_last_n < -1:
        raise ValueError("repeat_last_n must be at least -1")
    for pname, pval in (("presence_penalty", presence_penalty), ("frequency_penalty", frequency_penalty)):
        if type(pval) not in (int, float) or not math.isfinite(pval) or not -2 <= pval <= 2:
            raise ValueError(f"{pname} must be between -2 and 2")
    if seed is not None and (type(seed) is not int or seed < -1):
        raise ValueError("seed must be -1 or a nonnegative integer")


def _apply_penalties(logits, history_ids, repeat_penalty, repeat_last_n, presence_penalty, frequency_penalty):
    if repeat_last_n == 0 or not history_ids:
        return logits
    if repeat_penalty <= 0:
        repeat_penalty = 1.0
    if repeat_penalty == 1.0 and presence_penalty == 0.0 and frequency_penalty == 0.0:
        return logits
    window = history_ids if repeat_last_n < 0 else history_ids[-repeat_last_n:]
    if not window:
        return logits
    import torch
    logits = logits.clone()
    counts = {}
    for tid in window:
        counts[tid] = counts.get(tid, 0) + 1
    vocab_size = logits.shape[-1]
    for tid, count in counts.items():
        if not 0 <= tid < vocab_size:
            continue
        if repeat_penalty != 1.0:
            score = logits[:, tid]
            logits[:, tid] = torch.where(score < 0, score * repeat_penalty, score / repeat_penalty)
        if presence_penalty != 0.0:
            logits[:, tid] = logits[:, tid] - presence_penalty
        if frequency_penalty != 0.0:
            logits[:, tid] = logits[:, tid] - frequency_penalty * count
    return logits


def stream_tokens(model, backend, input_ids, *, max_tokens=128, temperature=0., top_p=1.,
                  top_k=0, min_p=0., repeat_penalty=1., repeat_last_n=64,
                  presence_penalty=0., frequency_penalty=0., seed=None, eos_token_ids=()):
    """Sample using a fresh sequence state on each invocation."""
    import torch
    _validate_sampling(max_tokens, temperature, top_p, top_k=top_k, min_p=min_p,
                       repeat_penalty=repeat_penalty, repeat_last_n=repeat_last_n,
                       presence_penalty=presence_penalty, frequency_penalty=frequency_penalty, seed=seed)
    generator = None
    if seed is not None and seed >= 0 and temperature > 0:
        generator = torch.Generator(device=input_ids.device).manual_seed(seed)
    history = [int(t) for t in input_ids[0].tolist()]
    with torch.inference_mode():
        scores, state = backend.forward_tokens(model, input_ids, state=None)
        for step in range(max_tokens):
            logits = scores[:, -1, :].float()
            if torch.isnan(logits).any() or torch.isposinf(logits).any() or not torch.isfinite(logits).any(dim=-1).all():
                raise ValueError("Model returned invalid token scores")
            logits = _apply_penalties(logits, history, repeat_penalty, repeat_last_n,
                                      presence_penalty, frequency_penalty)
            if temperature == 0:
                token = logits.argmax(-1, keepdim=True)
            else:
                scaled = logits / temperature
                if 0 < top_k < scaled.shape[-1]:
                    kth = torch.topk(scaled, top_k, dim=-1).values[..., -1:]
                    scaled = scaled.masked_fill(scaled < kth, float("-inf"))
                probs = torch.softmax(scaled, -1)
                if min_p > 0:
                    max_prob = probs.max(dim=-1, keepdim=True).values
                    probs = probs.masked_fill(probs < min_p * max_prob, 0.0)
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                if top_p < 1:
                    ordered, indices = probs.sort(descending=True)
                    exclude = ordered.cumsum(-1) - ordered >= top_p
                    ordered = ordered.masked_fill(exclude, 0)
                    selected = torch.multinomial(ordered, 1, generator=generator)
                    token = indices.gather(-1, selected)
                else:
                    token = torch.multinomial(probs, 1, generator=generator)
            ident = int(token.item())
            history.append(ident)
            yield ident
            if ident in eos_token_ids:
                break
            if step + 1 < max_tokens:
                scores, state = backend.forward_tokens(model, token, state=state)


def _match_stop_sequence(text, stops):
    earliest = None
    for seq in stops:
        idx = text.find(seq)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    return earliest


def generation_timings(prompt_n, count, first, last):
    """Measure sampled tokens, including reasoning, without counting prompt processing."""
    elapsed = last - first
    return {
        "prompt_n": prompt_n,
        "predicted_n": count,
        "predicted_per_second": (count - 1) / elapsed if count > 1 and elapsed > 0 else 0,
    }


class ReferenceEngine:
    def __init__(self, model, backend, tokenizer, name, ctx=4096, *, plan=InferencePlan()):
        self.plan = plan
        if plan.mode != "off":
            from . import transformers_backend
            if backend is transformers_backend:
                backend = RecurrentTransformer(plan)
            elif getattr(model.config, "model_type", None) == "ouro" and hasattr(backend, "OuroFeedback"):
                backend = backend.OuroFeedback(plan)
            else:
                raise ValueError("Use a compatible decoder for repeated passes and latent feedback")
            ctx = min(ctx, getattr(model.config, "max_position_embeddings", ctx))
        self.model, self.backend, self.tokenizer, self.name, self.ctx = model, backend, tokenizer, name, ctx
        self.lock = threading.Lock()

    def generate(self, ids, **kwargs):
        import torch
        tokens = torch.tensor([ids], dtype=torch.long, device=next(self.model.parameters()).device)
        return stream_tokens(self.model, self.backend, tokens, **kwargs)

    def reply(self, body):
        from .parameters import normalize_stop_sequences, truncate_messages
        if body.get("model", self.name) != self.name:
            raise ValueError(f"Available model: {self.name}")
        messages = tool_calls.messages_for_chat(body.get("messages"), render=True)
        options = tool_calls.tool_options(body)
        tools = options.get("tools", [])
        choice = options.get("tool_choice", "auto")
        if tools or any(m.get("tool_calls") or m["role"] == "tool" for m in messages):
            template = default_template(getattr(self.tokenizer, "chat_template", ""))
            if "tools" not in template_names(template) or tool_calls.OPEN not in template:
                raise ValueError("This model's chat template has no supported function tool format")
        calls = tool_calls.ToolStream(tools, parallel=options.get("parallel_tool_calls", True))
        raw_max_tokens = body.get("max_tokens", 512)
        if type(raw_max_tokens) is not int or (raw_max_tokens != -1 and raw_max_tokens < 1):
            raise ValueError("max_tokens must be -1 or a positive integer")
        temperature, top_p = body.get("temperature", 0.), body.get("top_p", 1.)
        top_k = body.get("top_k", 0)
        min_p = body.get("min_p", 0.)
        repeat_penalty = body.get("repeat_penalty", 1.)
        repeat_last_n = body.get("repeat_last_n", 64)
        presence_penalty = body.get("presence_penalty", 0.)
        frequency_penalty = body.get("frequency_penalty", 0.)
        seed = body.get("seed")
        stops = normalize_stop_sequences(body["stop"]) if body.get("stop") is not None else []
        tpl_kwargs = body.get("chat_template_kwargs")
        if tpl_kwargs is not None and not isinstance(tpl_kwargs, dict):
            raise ValueError("chat_template_kwargs must be a JSON object")
        max_input = body.get("max_input_tokens")
        if max_input is not None and (type(max_input) is not int or max_input < 1):
            raise ValueError("max_input_tokens must be a positive integer")
        overflow = body.get("overflow_policy", "error")
        if overflow not in ("error", "truncate"):
            raise ValueError("overflow_policy must be 'error' or 'truncate'")
        probe_max = 1 if raw_max_tokens == -1 else raw_max_tokens
        _validate_sampling(probe_max, temperature, top_p, top_k=top_k, min_p=min_p,
                           repeat_penalty=repeat_penalty, repeat_last_n=repeat_last_n,
                           presence_penalty=presence_penalty, frequency_penalty=frequency_penalty, seed=seed)

        def encode(msgs):
            return encode_messages(self.tokenizer, msgs, chat_template_kwargs=tpl_kwargs, tools=tools)

        limit = body.get("session_ctx", self.ctx)
        if type(limit) is not int or not 0 < limit <= self.ctx:
            raise ValueError("Invalid session context window")
        ctx = limit - self.plan.latent_steps
        if ctx < 2:
            raise ValueError("Latent positions leave insufficient context for a prompt and reply")
        if overflow == "truncate":
            reserve = (raw_max_tokens if 0 < raw_max_tokens < ctx
                       else max(1, min(512, ctx // 4)))
            ctx_limit = max(1, ctx - 1) if raw_max_tokens == -1 else max(1, ctx - reserve)
            limit = min(max_input, ctx_limit) if max_input is not None else ctx_limit
            messages, _, _ = truncate_messages(messages, lambda msgs: len(encode(msgs)), limit)
            ids = encode(messages)
        else:
            ids = encode(messages)
            if max_input is not None and len(ids) > max_input:
                raise ValueError(
                    f"Prompt uses {len(ids)} tokens, exceeding max_input_tokens ({max_input}). "
                    f"Shorten the prompt or switch overflow_policy to 'truncate'."
                )
        if not ids:
            raise ValueError("Encoded prompt is empty")
        if raw_max_tokens == -1 or (overflow == "truncate" and len(ids) < ctx and len(ids) + raw_max_tokens > ctx):
            max_tokens = max(1, ctx - len(ids))
        else:
            max_tokens = raw_max_tokens
        if len(ids) >= ctx or len(ids) + max_tokens > ctx:
            raise ValueError(f"Prompt plus reply exceeds the {ctx}-position context limit")
        eos = getattr(self.tokenizer, "eos_token_ids", None) or getattr(self.tokenizer, "eos_token_id", None)
        eos_ids = () if eos is None else (eos,) if isinstance(eos, int) else tuple(eos)
        decoder = ReplyDecoder(self.tokenizer, ids, tools=bool(tools))
        generated, emitted, text, start, first = [], "", "", time.perf_counter(), None
        last = start
        live_timings = body.get("stream") and (body.get("include_raw") or body.get("timings_per_token"))
        finish = "length"
        holdback = max((len(s) - 1 for s in stops), default=0)
        for ident in self.generate(ids, max_tokens=max_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                repeat_penalty=repeat_penalty, repeat_last_n=repeat_last_n,
                presence_penalty=presence_penalty, frequency_penalty=frequency_penalty,
                seed=seed, eos_token_ids=eos_ids):
            last = time.perf_counter()
            if first is None:
                first = last
            generated.append(ident)
            if ident in eos_ids:
                finish = "stop"
            text = decoder.decode(ident)
            stop_idx = _match_stop_sequence(text, stops) if stops else None
            if stop_idx is not None:
                finish = "stop"
                text = text[:stop_idx]
            # Tokenizers can hold an incomplete UTF-8 byte sequence at the tail.
            stable_text = text.rstrip("\ufffd")
            if stop_idx is None and holdback > 0 and ident not in eos_ids and len(stable_text) > holdback:
                emit_limit = len(stable_text) - holdback
            elif stop_idx is None and holdback > 0 and ident not in eos_ids:
                emit_limit = len(emitted)
            else:
                emit_limit = len(stable_text)
            safe_prefix = stable_text[:max(len(emitted), emit_limit)]
            if not safe_prefix.startswith(emitted):
                raise ValueError("Tokenizer changed an already streamed prefix")
            for chunk in decoder.deltas(safe_prefix, len(emitted)):
                for event in calls.feed(chunk):
                    if live_timings:
                        event["timings"] = generation_timings(len(ids), len(generated), first, last)
                    yield event
            emitted = safe_prefix
            if calls.done:
                break
            if stop_idx is not None:
                break
        # A truncated byte sequence cannot be completed after generation ends;
        # preserve the tokenizer's replacement character in the final output.
        if text.startswith(emitted) and text != emitted:
            for chunk in decoder.deltas(text, len(emitted)):
                yield from calls.feed(chunk)
        yield from calls.finish()
        if calls.count:
            finish = "tool_calls"
        elif choice == "required":
            raise ValueError("The model did not generate the required function call")
        elapsed = time.perf_counter() - start
        usage = {"prompt_tokens": len(ids), "completion_tokens": len(generated), "total_tokens": len(ids) + len(generated)}
        raw = {}
        if body.get("include_raw"):
            from .chat_format import raw_trace
            raw = {"raw": raw_trace(self.tokenizer, ids, generated)}
            if self.plan.mode != "off":
                raw["raw"]["note"] = (f"{self.plan.passes} pass(es) per position, {self.plan.latent_steps} "
                                      "continuous latent positions without printable token IDs.")
        info = {"inference":self.plan.describe()} if self.plan.mode != "off" else {}
        yield {**raw, **info, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage,
               "timings": {**generation_timings(len(ids), len(generated), first if first is not None else start, last),
                           "prompt_ms": ((first or start) - start) * 1000,
                           "prompt_per_second": len(ids) / max(1e-9, (first or start) - start),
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
            content, reasoning, usage, raw = "", "", None, None
            calls = []
            response = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()),
                        "model": self.server.engine.name}
            metadata = {}
            first_output = None
            for chunk in self.server.engine.reply(body):
                delta = chunk["choices"][0]["delta"]
                if stream:
                    chunk.update(response, object="chat.completion.chunk")
                    if not started:
                        delta["role"] = "assistant"
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        started = True
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    self.wfile.flush()
                else:
                    # A disconnected non-streaming caller cannot rely on a
                    # failed write to release its session before generation ends.
                    if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                        return
                    if delta and first_output is None:
                        first_output = time.time_ns() // 1_000_000
                    metadata.update({k: chunk[k] for k in ("inference", "timings", "thinking_prefix") if k in chunk})
                    content += delta.get("content", "")
                    reasoning += delta.get("reasoning_content", "")
                    for call in delta.get("tool_calls", []):
                        calls.append({k: v for k, v in call.items() if k != "index"})
                    usage = chunk.get("usage", usage)
                    raw = chunk.get("raw", raw)
                    finish = chunk["choices"][0]["finish_reason"]
            if stream:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                message = {"role": "assistant", "content": content}
                if first_output is not None:
                    metadata.setdefault("timings", {})["first_output_unix_ms"] = first_output
                if calls:
                    message.update(tool_calls=calls, content=content if content.strip() else None)
                if reasoning:
                    message["reasoning_content"] = reasoning
                self.json_reply(200, {**response, "object": "chat.completion", "choices": [{"index": 0, "message": message,
                                                  "finish_reason": finish}], "usage": usage,
                                      **metadata,
                                      **({"raw": raw} if raw else {})})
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
        parser.add_argument("--overlay", type=Path)
        parser.add_argument("--retrained", type=Path)
        parser.add_argument("--prefill-step-size", type=int, default=256)
        parser.add_argument("--inference-mode", choices=("off","loop","coconut","both"), default="off")
        parser.add_argument("--loop-passes", type=int, default=2)
        parser.add_argument("--latent-steps", type=int, default=1)
        parser.add_argument("--host", choices=("127.0.0.1",), default="127.0.0.1")
        parser.add_argument("--port", type=int, default=8083)
        parser.add_argument("--alias")
    else:
        parser.add_argument("--prompt", required=True)
        parser.add_argument("--max-tokens", type=int, default=128)
        parser.add_argument("--temperature", type=float, default=0.)
    args = parser.parse_args(argv)
    if serve and args.architecture == "mlx":
        from .mlx_latent import serve_modes
        return serve_modes(args, InferencePlan.parse(vars(args)))
    import torch
    from transformers import AutoTokenizer
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable to this PyTorch installation")
    if args.ctx_size < 1:
        parser.error("ctx-size must be positive")
    model, _, backend = load(args.model, args.device, architecture=args.architecture,
                            trust_pickle=args.trust_pickle, trust_remote_code=args.trust_remote_code)
    if serve and args.overlay:
        from .overlays import install_torch
        install_torch(model, args.overlay)
    if serve and args.retrained:
        from .retrain import TorchHead, read_patch
        head = TorchHead(model)
        head.apply(*read_patch(args.retrained, head.vocab))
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
    engine = ReferenceEngine(model, backend, tokenizer, args.alias or args.model.name, args.ctx_size,
                             plan=InferencePlan.parse(vars(args)))
    serve_engine(engine, args)


def serve_engine(engine, args):
    with ThreadingHTTPServer((args.host, args.port), ReferenceHandler) as server:
        server.engine = engine
        print(f"Reference server: http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
