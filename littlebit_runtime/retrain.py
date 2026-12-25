"""Offline, sparse output-head fine tuning for existing decoder variants.

Only rows supervised by this corpus are mutable. The softmax still uses the
whole vocabulary. For affine MLX heads we optimize within each group's
existing codebook, leaving the packed integers untouched.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from . import modes

DATA = Path(__file__).resolve().parents[1] / "data" / "qwen4_qat"
MAX_EPOCHS = 100
MAX_PATCH = 512 << 20


def unavailable(model):
    from .variants import features

    if not model.available or not features(model):
        return "Select a local LittleBit, Loop or Coconut variant."
    if model.backend == "mlx" and model.architecture in modes.MLX_ARCHES:
        return None
    if model.backend.startswith("hf-") and model.architecture in modes.HF_ARCHES:
        return None
    if model.backend.startswith("torch-") and model.architecture == "ouro":
        return None
    return "Retrain needs a supported MLX, Transformers or Ouro decoder."


def examples(tokenizer, qwen, limit):
    """Each assistant turn gets its own prompt, just as in generation."""
    rows = [json.loads(line) for line in (DATA / "train.jsonl").read_text().splitlines()]
    if len(rows) != 30:
        raise ValueError("Expected the 30-example QAT dataset.")
    tokens = {}
    if qwen:
        tokens = {r["id"]: r for r in map(json.loads, (DATA / "tokens.jsonl").read_text().splitlines())}
    result = []
    for row in rows:
        turns = []
        if qwen:
            data = tokens[row["id"]]
            ids, mask = data["input_ids"], data["assistant_masks"]
            if tokenizer.encode(row["text"], add_special_tokens=False) != ids or len(mask) != len(ids):
                raise ValueError("The QAT tokens do not match this Qwen4 tokenizer.")
            for start, flag in enumerate(mask):
                if flag and start and not mask[start - 1]:
                    end = next((i for i in range(start, len(ids)) if not mask[i]), len(ids))
                    turns.append((ids[:start], ids[start:end]))
        else:
            messages = row["messages"]
            for i, message in enumerate(messages):
                if message["role"] != "assistant":
                    continue
                # Use the selected model's vocabulary. Some base tokenizers
                # have no template, or cannot represent tools/system roles.
                prompt = answer = None
                if tokenizer.chat_template:
                    from jinja2 import TemplateError
                    try:
                        kwargs = dict(tokenize=False, tools=row["tools"] or None)
                        prefix = tokenizer.apply_chat_template(messages[:i], add_generation_prompt=True, **kwargs)
                        full = tokenizer.apply_chat_template(messages[:i+1], add_generation_prompt=False, **kwargs)
                        if full.startswith(prefix) and full[len(prefix):].strip():
                            prompt, answer = prefix, full[len(prefix):]
                            if message.get("tool_calls") and not all(
                                c["function"]["name"] in answer for c in message["tool_calls"]
                            ):
                                prompt = None
                    except (TemplateError, ValueError, TypeError, KeyError):
                        pass
                if not prompt:
                    # Match the role-prefix fallback of reference.encode_messages.
                    # Preserve tool metadata when the template lacks function support.
                    def content(m):
                        if m.get("tool_calls"):
                            return json.dumps(m["tool_calls"], ensure_ascii=False)
                        return m["content"]

                    prompt = ("tools: " + json.dumps(row["tools"], ensure_ascii=False) + "\n"
                              if row["tools"] else "")
                    prompt += "".join(f"{m['role']}: {content(m)}\n" for m in messages[:i]) + "assistant:"
                    answer = " " + content(message) + (tokenizer.eos_token or "\n")
                    turns.append((tokenizer.encode(prompt, add_special_tokens=True),
                                  tokenizer.encode(answer, add_special_tokens=False)))
                else:
                    turns.append((tokenizer.encode(prompt, add_special_tokens=False),
                                  tokenizer.encode(answer, add_special_tokens=False)))
        if not turns or len(turns) != sum(m["role"] == "assistant" for m in row["messages"]):
            raise ValueError(f"Missing assistant training targets in {row['id']}.")
        for prompt, answer in turns:
            if not prompt or not answer or len(prompt) + len(answer) > limit:
                raise ValueError(f"Example {row['id']} needs {len(prompt)+len(answer)} tokens. Model limit is {limit}.")
        result.append(turns)
    return result


def read_patch(path, vocab):
    import numpy as np
    from safetensors.numpy import load_file

    if path.is_symlink() or path.stat().st_size > MAX_PATCH:
        raise ValueError("Invalid retrained weights file.")
    patch = load_file(path)
    ids = patch.pop("ids", None)
    if (ids is None or ids.dtype != np.int32 or ids.ndim != 1 or not len(ids)
            or ids.min() < 0 or ids.max() >= vocab or not np.all(ids[1:] > ids[:-1])):
        raise ValueError("Invalid retrained token indices.")
    if set(patch) not in ({"weight"}, {"scales", "biases"}) or any(
        v.dtype != np.float32 or v.ndim != 2 or len(v) != len(ids) or not np.isfinite(v).all()
        for v in patch.values()
    ):
        raise ValueError("Invalid retrained output rows.")
    return ids, patch


class MLXHead:
    def __init__(self, model):
        import mlx.core as mx
        from .mlx_latent import _head

        self.model = model
        self.head = _head(model)
        self.vocab = self.head.weight.shape[0]
        self.quantized = self.head.weight.dtype == mx.uint32
        if self.quantized and (getattr(self.head, "mode", None) != "affine" or self.head.biases is None):
            raise ValueError("Retrain supports affine MLX output quantization only.")
        self.fields = ("scales", "biases") if self.quantized else ("weight",)

    def apply(self, ids, values):
        import mlx.core as mx

        if set(values) != set(self.fields):
            raise ValueError("Retrained output quantization mismatch.")
        index = mx.array(ids)
        for name, rows in values.items():
            data = getattr(self.head, name)
            if rows.shape != (len(ids), data.shape[1]):
                raise ValueError("Retrained output width mismatch.")
            data[index] = mx.array(rows).astype(data.dtype)
            setattr(self.head, name, data)
            mx.eval(data)

    def parameters(self, ids):
        import mlx.core as mx
        import numpy as np

        index = mx.array(ids)
        values = {k: np.array(getattr(self.head, k)[index].astype(mx.float32)) for k in self.fields}
        if self.quantized:
            # Dequantize just the selected rows with unit scale to recover
            # the *fixed* integer codes for differentiation.
            scale = mx.ones(values["scales"].shape)
            codes = mx.dequantize(self.head.weight[index], scale, mx.zeros_like(scale),
                                  group_size=self.head.group_size, bits=self.head.bits)
            groups = np.array(codes).reshape(*scale.shape, self.head.group_size)
            self.means = groups.mean(-1)
            self.centered = groups - self.means[..., None]
            self.squares = np.maximum((self.centered ** 2).sum(-1), 1e-8)
        return values

    def gradient(self, turns, plan, ids):
        import mlx.core as mx
        import numpy as np
        from .mlx_latent import recurrent_hidden, _logits

        index = mx.array(ids)
        total, count, grad = 0., 0, 0
        for prompt, answer in turns:
            hidden, state = recurrent_hidden(self.model, mx.array([prompt]), plan, batch_size=128)
            # The latent position predicts the first target. Subsequent
            # teacher-forced tokens reuse every pass's KV state.
            for start in range(0, len(answer), 32):
                labels = mx.array(answer[start:start+32])
                n = labels.size
                if start == 0:
                    h = hidden[:, -1:, :]
                    if n > 1:
                        tail, state = recurrent_hidden(self.model, labels[None, :-1], plan, state)
                        h = mx.concatenate([h, tail], axis=1)
                else:
                    inputs = mx.array([answer[start-1:start+n-1]])
                    h, state = recurrent_hidden(self.model, inputs, plan, state)
                logits = _logits(self.model, h)[0].astype(mx.float32)
                log_z = mx.logsumexp(logits, axis=1, keepdims=True)
                loss = (log_z[:, 0] - logits[mx.arange(n), labels]).sum()
                error = mx.exp(logits[:, index] - log_z) - (labels[:, None] == index)
                grad = grad + error.T @ h[0].astype(mx.float32)
                mx.eval(grad, loss)
                total += loss.item()
                count += n
        g = np.array(grad / count)
        if not self.quantized:
            return total / count, {"weight": g}
        # Project the dense gradient onto span{code, 1} per group.
        # Centering keeps scale and offset updates well conditioned.
        grouped = g.reshape(self.centered.shape)
        slope = (grouped * self.centered).sum(-1) / self.squares
        return total / count, {"scales": slope, "biases": grouped.mean(-1) - slope * self.means}


class TorchHead:
    def __init__(self, model):
        import torch

        self.model = model
        self.ouro = model.config.model_type == "ouro"
        self.head = model.lm_head if self.ouro else model.get_output_embeddings()
        if type(self.head) is not torch.nn.Linear or not self.head.weight.is_floating_point():
            raise ValueError("Retrain requires a standard floating-point Transformers output layer.")
        self.vocab = self.head.weight.shape[0]
        self.device = self.head.weight.device

    def apply(self, ids, values):
        import torch

        w = self.head.weight
        if set(values) != {"weight"} or values["weight"].shape != (len(ids), w.shape[1]):
            raise ValueError("Retrained output shape mismatch.")
        with torch.no_grad():
            w.index_copy_(0, torch.as_tensor(ids, device=self.device, dtype=torch.long),
                          torch.as_tensor(values["weight"], device=self.device, dtype=w.dtype))

    def parameters(self, ids):
        return {"weight": self.head.weight.detach()[ids.tolist()].float().cpu().numpy()}

    def gradient(self, turns, plan, ids):
        import torch

        if self.ouro:
            from .latent_models import OuroFeedback
            graph = OuroFeedback(plan)
        else:
            graph = modes.RecurrentTransformer(plan)
        with torch.no_grad():
            index = torch.tensor(ids, device=self.device, dtype=torch.long)
            total, count, grad = 0., 0, 0
            for prompt, answer in turns:
                def batch(items):
                    return torch.tensor([items], device=self.device)
                x, state = graph.hidden_tokens(self.model, batch(prompt))
                first = x[:, -1:, :]
                if len(answer) > 1:
                    tail, state = graph.hidden_tokens(self.model, batch(answer[:-1]), state=state)
                    first = torch.cat((first, tail), dim=1)
                for start in range(0, len(answer), 32):
                    h = first[0, start:start+32]
                    labels = batch(answer[start:start+32])[0]
                    scores = self.head(h).float().log_softmax(dim=-1)
                    total -= scores.gather(1, labels[:, None]).sum().item()
                    error = scores[:, index].exp() - (labels[:, None] == index).float()
                    grad = grad + error.T @ h.float()
                    count += len(labels)
        return total / count, {"weight": (grad / count).cpu().numpy()}


def train(head, corpus, plan, epochs, output, previous=None):
    import numpy as np
    from safetensors.numpy import save_file
    from .packing import _progress

    selected = {token for row in corpus for _, answer in row for token in answer}
    if previous:
        prior, params = read_patch(previous, head.vocab)
        head.apply(prior, params)
        selected.update(prior.tolist())
    if min(selected) < 0 or max(selected) >= head.vocab:
        raise ValueError("Training labels exceed the selected model vocabulary.")
    ids = np.array(sorted(selected), dtype=np.int32)
    params = head.parameters(ids)
    if sum(v.nbytes for v in params.values()) + ids.nbytes + 4096 > MAX_PATCH:
        raise ValueError("Output rows exceed the retraining memory limit.")
    original = {k: v.copy() for k, v in params.items()}
    rng = random.Random(42)
    total = len(corpus) * epochs
    print(f"Training {len(ids):,} output rows · {total} steps", flush=True)
    for epoch in range(epochs):
        started = time.monotonic()
        losses = []
        rng.shuffle(corpus)
        for i, turns in enumerate(corpus):
            loss, gradients = head.gradient(turns, plan, ids)
            losses.append(loss)
            norm = np.sqrt(sum(np.sum(g*g) for g in gradients.values()))
            if not np.isfinite(loss) or not np.isfinite(norm):
                raise ValueError("Non-finite training loss or gradient. No model saved.")
            # Clipped SGD with FP32 master rows. Forward passes always use
            # the checkpoint's own dtype and original packed representation.
            # Group projection averages across many columns. Give affine
            # rows enough headroom to cross BF16 rounding boundaries.
            rate = min(0.2 if "scales" in params else 0.005, 0.02 / max(1e-8, float(norm)))
            for k in params:
                params[k] -= rate * gradients[k]
            head.apply(ids, params)
            _progress(f"Epoch {epoch+1}/{epochs} · loss {loss:.3f}", epoch * len(corpus) + i + 1, total)
        elapsed = time.monotonic() - started
        print(f"Epoch {epoch+1}/{epochs} complete · mean loss {np.mean(losses):.4f} · {elapsed:.1f}s", flush=True)
    print("Checking and saving output weights…", flush=True)
    # Store the values actually used by inference, including dtype rounding.
    final = head.parameters(ids)
    if not all(np.isfinite(v).all() for v in final.values()):
        raise ValueError("Non-finite output weights. No model saved.")
    if all(np.array_equal(original[k], v) for k, v in final.items()):
        raise ValueError("No output weights changed at this precision. Try more epochs.")
    save_file({"ids": ids, **final}, output)


def main():
    from .packing import _progress
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("backend")
    parser.add_argument("epochs", type=int, choices=range(1, MAX_EPOCHS+1))
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--inference-mode")
    parser.add_argument("--loop-passes", type=int)
    parser.add_argument("--latent-steps", type=int)
    args = parser.parse_args()
    plan = modes.InferencePlan.parse(vars(args))
    config = json.loads((args.source / "config.json").read_text())
    text = config.get("text_config", config)
    limit = text.get("max_position_embeddings") or text.get("n_positions") or 4096
    tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True, trust_remote_code=False)
    corpus = examples(tokenizer, config["model_type"] in modes.QWEN4, limit - plan.latent_steps)
    _progress("Loading selected weights", 0, len(corpus)*args.epochs)
    if args.backend == "mlx":
        from .mlx_latent import load_decoder
        model, _, _ = load_decoder(args.source, args.overlay)
        head = MLXHead(model)
    else:
        from .reference import load
        model, _, _ = load(args.source, args.backend.split("-")[1],
                           architecture="transformers" if args.backend.startswith("hf-") else None)
        if args.overlay:
            from .overlays import install_torch
            install_torch(model, args.overlay)
        head = TorchHead(model)
    train(head, corpus, plan, args.epochs, args.output, args.previous)


if __name__ == "__main__":
    main()
