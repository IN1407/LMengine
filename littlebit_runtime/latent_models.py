"""Portable Ouro recurrent-depth inference, without executing checkpoint code.

Ouro shares transformer layer weights across latent iterations; each iteration
has a separate KV cache. Tensor names/equations follow ByteDance/Ouro-1.4B at
574fa66cb8bf5abdc979642d01cf2b79b16bfab1 (Apache-2.0, Qwen-derived code).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class Attention(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.cfg, self.index = cfg, index
        for name, heads in (("q_proj", cfg.num_attention_heads), ("k_proj", cfg.num_key_value_heads), ("v_proj", cfg.num_key_value_heads)):
            setattr(self, name, nn.Linear(cfg.hidden_size, heads * cfg.head_dim, bias=False))
        self.o_proj = nn.Linear(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, bias=False)

    def forward(self, x, offset, old):
        cfg = self.cfg
        b, length, _ = x.shape
        q, k, v = [getattr(self, name)(x).reshape(b, length, heads, cfg.head_dim).transpose(1, 2)
                   for name, heads in (("q_proj", cfg.num_attention_heads), ("k_proj", cfg.num_key_value_heads), ("v_proj", cfg.num_key_value_heads))]
        inv = cfg.rope_theta ** (-torch.arange(0, cfg.head_dim, 2, device=x.device).float() / cfg.head_dim)
        angles = torch.outer(torch.arange(offset, offset + length, device=x.device), inv)
        angles = torch.cat((angles, angles), -1)[None, None]
        def rotate(value):
            a, z = value.chunk(2, -1)
            return value * angles.cos().to(value.dtype) + torch.cat((-z, a), -1) * angles.sin().to(value.dtype)
        q, k = rotate(q), rotate(k)
        if old is not None:
            k, v = torch.cat((old[0], k), 2), torch.cat((old[1], v), 2)
        repeats = cfg.num_attention_heads // cfg.num_key_value_heads
        query = torch.arange(offset, offset + length, device=x.device)[:, None]
        keys = torch.arange(k.shape[2], device=x.device)[None, :]
        allowed = keys <= query
        if cfg.layer_types[self.index] == "sliding_attention":
            allowed &= keys > query - cfg.sliding_window
        value = F.scaled_dot_product_attention(q, k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1), attn_mask=allowed)
        return self.o_proj(value.transpose(1, 2).reshape(b, length, -1)), (k, v)


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps), RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.input_layernorm_2, self.post_attention_layernorm_2 = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps), RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn, self.mlp = Attention(cfg, index), MLP(cfg)

    def forward(self, x, offset, state):
        value, state = self.self_attn(self.input_layernorm(x), offset, state)
        x = x + self.input_layernorm_2(value)
        return x + self.post_attention_layernorm_2(self.mlp(self.post_attention_layernorm(x))), state


class Ouro(nn.Module):
    def __init__(self, values):
        super().__init__()
        if values.get("model_type") != "ouro":
            raise ValueError("Only the actual Ouro architecture is supported by this adapter")
        defaults = dict(head_dim=values["hidden_size"] // values["num_attention_heads"],
                        num_key_value_heads=values["num_attention_heads"], rms_norm_eps=1e-6,
                        total_ut_steps=4, early_exit_threshold=1., early_exit_step=None,
                        rope_theta=10000., rope_scaling=None, tie_word_embeddings=False,
                        hidden_act="silu", max_position_embeddings=65536, sliding_window=None)
        self.config = cfg = SimpleNamespace(**{**defaults, **values})
        if cfg.head_dim % 2 or cfg.num_attention_heads % cfg.num_key_value_heads or not 1 <= cfg.total_ut_steps <= 64:
            raise ValueError("Invalid Ouro attention dimensions or recurrent step count")
        if cfg.hidden_act != "silu" or cfg.rope_scaling is not None:
            raise ValueError("Ouro adapter supports the released SiLU/default-RoPE configurations")
        if not hasattr(cfg, "layer_types"):
            cfg.layer_types = ["full_attention"] * cfg.num_hidden_layers
        if len(cfg.layer_types) != cfg.num_hidden_layers or any(kind not in {"full_attention", "sliding_attention"} for kind in cfg.layer_types):
            raise ValueError("Invalid Ouro layer_types")
        if "sliding_attention" in cfg.layer_types and (not cfg.sliding_window or cfg.sliding_window < 1):
            raise ValueError("Ouro sliding attention requires a positive window")
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.model.layers = nn.ModuleList(Layer(cfg, index) for index in range(cfg.num_hidden_layers))
        self.model.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.model.early_exit_gate = nn.Linear(cfg.hidden_size, 1)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight


def load_model(path, device="cpu", trust_remote_code=False):
    # This loader implements the graph itself; trust_remote_code is unnecessary.
    path = Path(path).resolve()
    config = json.loads((path / "config.json").read_text())
    model = Ouro(config)
    weights = {}
    if (path / "model.safetensors.index.json").is_file():
        index = json.loads((path / "model.safetensors.index.json").read_text())
        names = sorted(set(index["weight_map"].values()))
    else:
        names = ["model.safetensors"] if (path / "model.safetensors").is_file() else ["pytorch_model.bin"]
    for name in names:
        target = (path / name).resolve()
        if not target.is_relative_to(path):
            raise ValueError("Checkpoint shard escapes its model directory")
        if target.suffix == ".safetensors":
            from safetensors.torch import load_file
            shard = load_file(target)
        else:
            shard = torch.load(target, map_location="cpu", weights_only=True)
        if weights.keys() & shard.keys():
            raise ValueError("Duplicate checkpoint tensor across shards")
        weights.update(shard)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), model.config


@torch.inference_mode()
def forward_tokens(model, input_ids, state=None):
    if input_ids.ndim != 2 or not input_ids.shape[1]:
        raise ValueError("Expected [batch, nonempty sequence] token IDs")
    hidden, state = forward_hidden(model, model.model.embed_tokens(input_ids.to(model.lm_head.weight.device)), state)
    return model.lm_head(hidden), state


class OuroFeedback:
    """Run the checkpoint's trained iterations exactly once per position."""

    def __init__(self, plan):
        self.plan = plan

    def forward_tokens(self, model, input_ids, state=None):
        hidden, state = self.hidden_tokens(model, input_ids, state)
        return model.lm_head(hidden[:, -1:, :]), state

    def hidden_tokens(self, model, input_ids, state=None):
        fresh = state is None
        x = model.model.embed_tokens(input_ids)
        hidden, state = forward_hidden(model, x, state)
        if fresh:
            for _ in range(self.plan.latent_steps):
                hidden, state = forward_hidden(model, hidden[:, -1:, :], state)
        return hidden, state


def forward_hidden(model, x, state):
    length = x.shape[1]
    offset, old = (0, {}) if state is None else state
    cfg = model.config
    if offset + length > cfg.max_position_embeddings:
        raise ValueError("Ouro maximum positions exceeded")
    with torch.inference_mode():
        caches, hidden, gates = {}, [], []
        for iteration in range(cfg.total_ut_steps):
            for index, layer in enumerate(model.model.layers):
                key = (iteration, index)
                x, caches[key] = layer(x, offset, old.get(key))
            x = model.model.norm(x)
            hidden.append(x)
            gates.append(model.model.early_exit_gate(x).squeeze(-1))
        selected = x
        if cfg.early_exit_step is not None and 0 <= cfg.early_exit_step < len(hidden):
            selected = hidden[cfg.early_exit_step]
        elif cfg.early_exit_threshold is not None:
            remain, pdf = torch.ones_like(gates[0]), []
            for index, gate in enumerate(gates):
                probability = gate.sigmoid()
                pdf.append(remain if index == len(gates) - 1 else probability * remain)
                remain = remain * (1 - probability)
            reached = torch.stack(pdf, -1).cumsum(-1) >= cfg.early_exit_threshold
            indices = reached.float().argmax(-1)
            indices = torch.where(reached.any(-1), indices, len(hidden) - 1)
            selected = torch.stack(hidden, 2).gather(2, indices[..., None, None].expand(-1, -1, 1, cfg.hidden_size)).squeeze(2)
        return selected, (offset + length, caches)
