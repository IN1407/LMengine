"""Serve an explicitly marked, local one-slot Coconut Gemma 4 checkpoint."""
from __future__ import annotations

import argparse
import importlib.util
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
import threading
import time

from .parameters import normalize_stop_sequences, truncate_messages
from .reference import ReferenceHandler, _apply_penalties, _match_stop_sequence, _validate_sampling


def load(path: Path, device: str):
    import torch
    from transformers import AutoTokenizer, Gemma4ForCausalLM
    from transformers.utils import logging as hf_logging

    settings = json.loads((path / "coconut_config.json").read_text())
    if settings.get("latent_steps") != 1 or settings.get("requires_custom_inference") is not True:
        raise ValueError("Expected a one-slot Coconut checkpoint")
    module_path = path / "coconut_gemma.py"
    spec = importlib.util.spec_from_file_location("lmengine_local_coconut", module_path)
    if spec is None or spec.loader is None:
        raise ValueError("Coconut checkpoint is missing coconut_gemma.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        base, loading = Gemma4ForCausalLM.from_pretrained(
            path, key_mapping={r"^model\.language_model\.": "model."},
            output_loading_info=True, local_files_only=True, trust_remote_code=False,
            dtype=torch.float16, attn_implementation="sdpa")
    finally:
        hf_logging.set_verbosity(verbosity)
    missing = set(loading.get("missing_keys", []))
    if base.config.tie_word_embeddings and base.lm_head.weight is base.model.embed_tokens.weight:
        missing.discard("lm_head.weight")
    if missing or loading.get("error_msgs") or loading.get("mismatched_keys"):
        raise RuntimeError("Merged text model failed strict loading: " + str(loading))
    bad = [key for key in loading.get("unexpected_keys", []) if "language_model" in key]
    if bad:
        raise RuntimeError("Unconsumed language weights: " + str(bad[:10]))
    target = torch.device(device)
    if device == "mps":
        table = base.model.embed_tokens_per_layer
        cpu_weight = table.weight.detach().cpu()
        base.model.embed_tokens_per_layer = None
        try:
            base.to(target)
        finally:
            base.model.embed_tokens_per_layer = table
        module.enable_chunked_gemma(base, query_chunk=256, stream_keys=2048, stream_threshold=16384)
        module.offload_frozen_ple(base, cpu_weight)
        # The frozen lookup stays on CPU, while Gemma's layer projections run on MPS.
        original_ple = base.model.get_per_layer_inputs
        base.model.get_per_layer_inputs = lambda ids, embeds=None: original_ple(ids, embeds).to(target)
    elif device == "cuda":
        base.to(target)
    base.eval()
    model = module.CoconutGemma(base, latent_steps=1).eval()
    return model, tokenizer, target


class CoconutEngine:
    def __init__(self, model, tokenizer, device, name, ctx):
        self.model, self.tokenizer, self.device, self.name, self.ctx = model, tokenizer, device, name, ctx
        self.lock = threading.Lock()

    def reply(self, body):
        import torch
        if body.get("model", self.name) != self.name:
            raise ValueError(f"Available model: {self.name}")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) and
                m.get("role") in {"user", "assistant", "system"} and isinstance(m.get("content"), str) for m in messages):
            raise ValueError("Expected text chat messages")
        raw_max_tokens = body.get("max_tokens", 128)
        if type(raw_max_tokens) is not int or (raw_max_tokens != -1 and raw_max_tokens < 1):
            raise ValueError("max_tokens must be -1 or a positive integer")
        temperature, top_p = body.get("temperature", 0), body.get("top_p", 1)
        top_k = body.get("top_k", 0)
        min_p = body.get("min_p", 0.)
        repeat_penalty = body.get("repeat_penalty", 1.)
        repeat_last_n = body.get("repeat_last_n", 64)
        presence_penalty = body.get("presence_penalty", 0.)
        frequency_penalty = body.get("frequency_penalty", 0.)
        seed = body.get("seed")
        stops = normalize_stop_sequences(body["stop"]) if body.get("stop") is not None else []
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

        def encode_prompt(candidate_msgs):
            protocol = {"tools": [], "messages": [{"role": m["role"], "content": m["content"]} for m in candidate_msgs]}
            text = ("Predict the next assistant message as a JSON object.\n"
                    + json.dumps(protocol, ensure_ascii=False, separators=(",", ":"))
                    + "\nAssistant JSON:\n")
            return self.tokenizer.encode(text, add_special_tokens=True)

        ctx_cap = min(self.ctx, 57344, body.get("session_ctx", self.ctx))
        if overflow == "truncate":
            reserve = (raw_max_tokens if 0 < raw_max_tokens < ctx_cap - 1
                       else max(1, min(512, ctx_cap // 4)))
            ctx_limit = max(1, ctx_cap - 2) if raw_max_tokens == -1 else max(1, ctx_cap - reserve - 1)
            limit = min(max_input, ctx_limit) if max_input is not None else ctx_limit
            messages, _, _ = truncate_messages(messages, lambda m: len(encode_prompt(m)), limit)
        prefix = encode_prompt(messages)
        if overflow == "error" and max_input is not None and len(prefix) > max_input:
            raise ValueError(
                f"Prompt uses {len(prefix)} tokens, exceeding max_input_tokens ({max_input}). "
                f"Shorten the prompt or switch overflow_policy to 'truncate'."
            )
        if raw_max_tokens == -1 or (overflow == "truncate" and len(prefix) + 1 < ctx_cap and len(prefix) + raw_max_tokens + 1 > ctx_cap):
            max_tokens = max(1, ctx_cap - len(prefix) - 1)
        else:
            max_tokens = raw_max_tokens
        if len(prefix) + 1 >= ctx_cap or len(prefix) + max_tokens + 1 > ctx_cap:
            raise ValueError(f"Prompt plus reply exceeds the {ctx_cap}-position context limit")
        ids = torch.tensor([prefix], dtype=torch.long, device=self.device)
        generator = torch.Generator(device=self.device).manual_seed(seed) if (seed is not None and seed >= 0 and temperature > 0) else None
        history = list(prefix)
        start = time.perf_counter()
        first = None
        generated = []
        decoded = ""
        emitted = ""
        finish = "length"
        holdback = max((len(s) - 1 for s in stops), default=0)
        with torch.inference_mode():
            token_ids, embeds = self.model.prepare(ids, ids[:, :0], self.tokenizer.bos_token_id)
            for _ in range(max_tokens):
                hidden = self.model.hidden(token_ids, embeds)[:, -1:, :]
                scores = self.model.base.lm_head(hidden).float()[:, -1, :]
                scores = _apply_penalties(scores, history, repeat_penalty, repeat_last_n,
                                          presence_penalty, frequency_penalty)
                if temperature == 0:
                    token = scores.argmax(-1, keepdim=True)
                else:
                    scaled = scores / temperature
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
                        excluded = ordered.cumsum(-1) - ordered >= top_p
                        chosen = torch.multinomial(ordered.masked_fill(excluded, 0), 1, generator=generator)
                        token = indices.gather(-1, chosen)
                    else:
                        token = torch.multinomial(probs, 1, generator=generator)
                ident = int(token.item())
                first = first or time.perf_counter()
                generated.append(ident)
                history.append(ident)
                if ident == self.tokenizer.eos_token_id:
                    finish = "stop"
                decoded = self.tokenizer.decode(generated, skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False)
                stop_idx = _match_stop_sequence(decoded, stops) if stops else None
                if stop_idx is not None:
                    finish = "stop"
                    decoded = decoded[:stop_idx]
                stable = decoded.rstrip("\ufffd")
                if stop_idx is None and holdback > 0 and ident != self.tokenizer.eos_token_id and len(stable) > holdback:
                    emit_limit = len(stable) - holdback
                elif stop_idx is None and holdback > 0 and ident != self.tokenizer.eos_token_id:
                    emit_limit = len(emitted)
                else:
                    emit_limit = len(stable)
                safe_prefix = stable[:max(len(emitted), emit_limit)]
                if not safe_prefix.startswith(emitted):
                    raise ValueError("Tokenizer changed an already streamed prefix")
                delta = safe_prefix[len(emitted):]
                emitted = safe_prefix
                if delta:
                    yield {"choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}]}
                if finish == "stop":
                    break
                token_ids = torch.cat([token_ids, token], dim=1)
                embeds = torch.cat([embeds, self.model.base.get_input_embeddings()(token)], dim=1)
        if decoded.startswith(emitted) and decoded != emitted:
            yield {"choices": [{"index": 0, "delta": {"content": decoded[len(emitted):]}, "finish_reason": None}]}
        count = len(generated)
        raw = {}
        if body.get("include_raw"):
            from .chat_format import raw_trace
            trace = raw_trace(self.tokenizer, prefix, generated, protocol="MCPilot trained JSON protocol; one continuous latent slot after the prompt")
            trace["latent_slots"] = 1
            raw = {"raw": trace}
        yield {**raw, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
               "usage": {"prompt_tokens": len(prefix) + 1, "completion_tokens": count,
                         "total_tokens": len(prefix) + 1 + count},
               "timings": {"prompt_n": len(prefix) + 1, "predicted_n": count,
                           "predicted_per_second": max(0, count - 1) / max(1e-9, time.perf_counter() - (first or start)),
                           "total_ms": (time.perf_counter() - start) * 1000}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--alias")
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--host", choices=("127.0.0.1",), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8084)
    args = parser.parse_args(argv)
    if args.ctx_size < 1:
        parser.error("ctx-size must be positive")
    model, tokenizer, device = load(args.model.resolve(), args.device)
    arrays = {id(tensor): tensor for tensor in list(model.parameters()) + list(model.buffers())}
    print(f"littlebit_model_bytes={sum(t.numel() * t.element_size() for t in arrays.values())}", file=sys.stderr, flush=True)
    engine = CoconutEngine(model, tokenizer, device, args.alias or args.model.name, args.ctx_size)
    with ThreadingHTTPServer((args.host, args.port), ReferenceHandler) as server:
        server.engine = engine
        print(f"Coconut server: http://{args.host}:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
