"""Instance-local bindings to the MLX SDK and LMengine text worker."""

from concurrent.futures import ThreadPoolExecutor
import secrets
import sys
import threading

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import apply_min_p, apply_top_k, apply_top_p, make_logits_processors

from littlebit_runtime.mlx_latent import _hidden, _logits, load_decoder
from littlebit_runtime.reference import ReferenceEngine, serve_engine
from littlebit_runtime.chat_format import template_options, template_messages
from littlebit_runtime.web import Model


class IndexedAttention(nn.Module):
    """Keep the checkpoint's learned selector, rotations, gate and projections."""

    def __init__(self, attention, kernel):
        super().__init__()
        self.base = attention
        self.kernel = kernel

    def __call__(self, x, mask=None, cache=None, position_ids=None, position_embeddings=None):
        if x.shape[0] != 1 or (mask is not None and not (isinstance(mask, str) and mask == "causal")):
            raise ValueError("Packed QSA requires a single unpadded text sequence per session")
        a = self.base
        selection = a.indexer.select(x, cache, position_ids)
        if selection is not None and not selection.zero_padding:
            raise ValueError("Padded QSA is unsupported")
        q, _, _, gate, _ = a._prepare_projected_qkv(
            a.q_proj(x), a.k_proj(x), a.v_proj(x), cache, position_ids, position_embeddings, None
        )
        picks = None if selection is None else selection.selected_blocks
        out = self.kernel.attend(q, cache, picks, a.indexer.compress_ratio, a.scale)
        return a.o_proj(out.transpose(0, 2, 1, 3).reshape(*gate.shape) * mx.sigmoid(gate))


def install(model, ext, plan):
    """Adapt only this worker's full attention layers. Do not touch recurrent layers."""
    if not plan["sparse"]:
        return None
    kernel = ext.PackedAttention()
    layers = [layer for layer in model.model.layers if not layer.is_linear]
    if not layers or any(not hasattr(layer.self_attn, "indexer") for layer in layers):
        raise ValueError("The selected checkpoint does not implement indexed Qwen4 attention")
    for layer in layers:
        layer.self_attn = IndexedAttention(layer.self_attn, kernel)
    return kernel


def make_cache(model, bits):
    caches = make_prompt_cache(model)
    if not bits:
        return caches
    converted = 0
    for i, entry in enumerate(caches):
        if hasattr(entry, "update_and_fetch"):
            if not hasattr(entry, "to_quantized"):
                raise ValueError(f"Unsupported attention cache {type(entry).__name__}")
            caches[i] = entry.to_quantized(group_size=64, bits=bits)
            converted += 1
    if not converted:
        raise ValueError("This model has no quantizable KV layers")
    return caches


class Session:
    """Model and sampler callbacks for the Rust verifier, owned by one request."""

    def __init__(self, model, plan, ids, options):
        self.model = model
        self.cache = make_cache(model, plan["kv_bits"])
        self.history = list(ids)
        self.options = options
        self.snapshot = None
        seed = options["seed"]
        self.key = mx.random.key(seed if seed is not None and seed >= 0 else secrets.randbits(32))
        window = options["repeat_last_n"]
        self.window = plan["context"] if window == -1 else window
        repeat = options["repeat_penalty"]
        self.processors = (
            make_logits_processors(
                repetition_penalty=repeat if repeat not in (0, 1) else None,
                presence_penalty=options["presence_penalty"] or None,
                frequency_penalty=options["frequency_penalty"] or None,
                repetition_context_size=self.window,
                presence_context_size=self.window,
                frequency_context_size=self.window,
            )
            if self.window
            else []
        )

    def checkpoint(self):
        # KV updates are append-only. Retain just the offset for those layers.
        # DeltaNet, convolution and PLE replace arrays, so keep their prior state.
        self.snapshot = []
        for entry in self.cache:
            if hasattr(entry, "update_and_fetch") and entry.is_trimmable():
                self.snapshot.append(entry.offset)
            elif hasattr(entry, "cache") and isinstance(entry.cache, list):
                self.snapshot.append([None if x is None else mx.array(x) for x in entry.cache])
            else:
                raise ValueError(f"Draft rollback unsupported for {type(entry).__name__}")

    def restore(self, valid):
        for entry, saved in zip(self.cache, self.snapshot):
            if isinstance(saved, int):
                count = entry.offset - saved
                if count <= 0 or entry.trim(count) != count:
                    raise ValueError("Could not restore draft cache position")
            else:
                entry.cache = saved
        self.consume(valid)

    def commit(self):
        self.snapshot = None

    def hidden(self, ids):
        return _hidden(self.model, mx.array([ids], dtype=mx.int32), self.cache)

    def consume(self, ids):
        mx.eval(self.hidden(ids))

    def forward(self, ids, verify):
        hidden = self.hidden(ids)
        logits = _logits(self.model, hidden if verify else hidden[:, -1:, :])[0].astype(mx.float32)
        if not mx.all(mx.isfinite(logits)).item():
            raise ValueError("Non-finite logits")
        return logits

    def sample(self, scores, i):
        logits = scores[i : i + 1]
        for processor in self.processors:
            logits = processor(mx.array(self.history[-self.window :]), logits)
        p = self.options
        if p["temperature"] == 0:
            token = mx.argmax(logits, axis=-1)
        else:
            probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            if 0 < p["top_p"] < 1:
                probs = apply_top_p(probs, p["top_p"])
            if p["min_p"] > 0:
                probs = apply_min_p(probs, p["min_p"])
            if 0 < p["top_k"] < logits.shape[-1]:
                probs = apply_top_k(probs, p["top_k"])
            self.key, key = mx.random.split(self.key)
            token = mx.random.categorical(probs / p["temperature"], key=key)
        choice = int(token.item())
        self.history.append(choice)
        return choice


def serve(ext, args, plan):
    if not mx.metal.is_available():
        raise ValueError("MLX needs an available Apple GPU")
    if args.expert_mib:
        from paging import load_paged

        model, tokenizer = load_paged(ext, args.model, args.expert_mib)
    else:
        model, tokenizer, _ = load_decoder(args.model)
    install(model, ext, plan)
    make_cache(model, plan["kv_bits"])  # Check cache compatibility before accepting work.
    descriptor = Model(args.alias, args.alias, "mlx", args.model, architecture=plan["architecture"])
    request = threading.local()

    class AppleEngine(ReferenceEngine):
        def reply(self, body):
            if args.managed:
                # The gateway already applied the model's template options.
                for chunk in super().reply(body):
                    if plan["ngram"] and chunk.get("usage"):
                        chunk["timings"].update(draft_n=request.decoder.drafted,
                                                draft_n_accepted=request.decoder.accepted)
                    yield chunk
                return
            body = dict(body)
            for key, kind in (("reasoning_effort", str), ("enable_thinking", bool)):
                if key in body and not isinstance(body[key], kind):
                    raise ValueError(f"Invalid {key}")
            body["chat_template_kwargs"] = template_options(
                descriptor, self.plan, body, body.get("chat_template_kwargs")
            )
            body["messages"] = template_messages(descriptor, body.get("messages"))
            if "max_completion_tokens" in body:
                limit = body.pop("max_completion_tokens")
                if body.get("max_tokens") not in (None, limit):
                    raise ValueError("Conflicting completion limits")
                body["max_tokens"] = limit
            yield from super().reply(body)

        def generate(self, ids, **options):
            step = plan["prefill"]
            if args.managed and step < plan["prefill_max"]:
                # Bound QSA scratch space by the actual prompt, not the maximum window.
                blocks = (len(ids) + plan["index_ratio"] - 1) // plan["index_ratio"]
                step = min(plan["prefill_max"], max(1, (64 << 20) // (blocks * 4 * 8)))
            decoder = request.decoder = ext.Decoder(
                list(ids),
                self.ctx,
                options["max_tokens"],
                step,
                plan["ngram"],
                list(options["eos_token_ids"]),
            )
            session = compute.submit(Session, model, plan, ids, options).result()
            try:
                while batch := compute.submit(decoder.step, session).result():
                    yield from batch
            finally:
                if decoder.drafted:
                    print(f"Draft tokens accepted {decoder.accepted}/{decoder.drafted}", file=sys.stderr)

    engine = AppleEngine(model, None, tokenizer, args.alias, args.ctx_size)
    engine.lock = threading.BoundedSemaphore(2)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="apple-decode") as compute:
        serve_engine(engine, args)
