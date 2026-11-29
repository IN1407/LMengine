"""Portable Based hybrid LM, using the authors' unfused inference equations.

Provenance: HazyResearch/based (Apache-2.0), models/gpt.py, block.py,
mixers/convolution.py, linear_attention.py and slide_attention.py at the pin
in docs/reference-sources.json. This implementation replaces CUDA-only
fusion with PyTorch and preserves the released checkpoint parameter names.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .official_models import based_taylor_attention


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class BaseConv(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        expanded = cfg.get("expand_proj", 2) * width
        self.inner = expanded // 2
        self.kernel = cfg.get("kernel_size", 3)
        self.in_proj = nn.Linear(width, expanded, bias=cfg.get("use_bias", True))
        self.out_proj = nn.Linear(self.inner, width, bias=cfg.get("use_bias", True))
        self.conv = nn.Module()
        self.conv.conv = nn.Conv1d(self.inner, self.inner, self.kernel, groups=self.inner, bias=False)

    def forward(self, x, state, offset):
        u, gate = self.in_proj(x).chunk(2, -1)
        previous = u.new_zeros(u.shape[0], self.inner, self.kernel - 1) if state is None else state
        joined = torch.cat((previous, u.transpose(1, 2)), -1)
        value = self.conv.conv(joined).transpose(1, 2)
        next_state = joined[:, :, -(self.kernel - 1):] if self.kernel > 1 else joined[:, :, :0]
        return self.out_proj(F.silu(value) * gate), next_state


class LinearAttention(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.heads = cfg.get("num_heads", 16)
        self.features = cfg.get("feature_dim", 16)
        self.dim = cfg.get("head_dim") or width // self.heads
        self.eps = cfg.get("eps", 1e-12)
        self.proj_q = nn.Linear(width, self.heads * self.features, bias=False)
        self.proj_k = nn.Linear(width, self.heads * self.features, bias=False)
        self.proj_v = nn.Linear(width, self.heads * self.dim, bias=False)
        self.out_proj = nn.Linear(self.heads * self.dim, width, bias=False)
        if cfg.get("parallel_implementation") == "tk":
            raise ValueError("Based TK benchmark uses an extra gated normalization and is not a released quadratic checkpoint")

    def forward(self, x, state, offset):
        b, length, _ = x.shape
        q, k = [proj(x).reshape(b, length, self.heads, self.features).transpose(1, 2) for proj in (self.proj_q, self.proj_k)]
        v = self.proj_v(x).reshape(b, length, self.heads, self.dim).transpose(1, 2)
        value, state = based_taylor_attention(q, k, v, state, self.eps)
        return self.out_proj(value.transpose(1, 2).reshape(b, length, -1)), state


class SlidingAttention(nn.Module):
    def __init__(self, width, cfg, global_cfg, index):
        super().__init__()
        self.heads = cfg.get("num_heads", global_cfg.get("n_head", 16))
        self.kv_heads = global_cfg.get("n_head_kv") or self.heads
        self.dim = width // self.heads
        if width % self.heads or self.heads % self.kv_heads:
            raise ValueError("Invalid Based attention head dimensions")
        # The author's SlidingAttention halves the configured total window.
        configured_window = cfg.get("window_size", -1)
        self.window = -1 if configured_window == -1 else configured_window // 2
        self.rotary_dim = int(global_cfg.get("rotary_emb_fraction", 0) * self.dim)
        if global_cfg.get("rotary_emb_scale_base") or global_cfg.get("attn_dwconv"):
            raise ValueError("Based xPos and attention depthwise convolution are not implemented")
        self.interleaved = global_cfg.get("rotary_emb_interleaved", False)
        self.rotary_emb = nn.Module()
        self.rotary_emb.register_buffer("inv_freq", 1 / (global_cfg.get("rotary_emb_base", 10000.) **
            (torch.arange(0, self.rotary_dim, 2).float() / max(1, self.rotary_dim))), persistent=False)
        self.scale = self.dim ** -.5 if global_cfg.get("scale_attn_weights", True) else 1.
        if global_cfg.get("scale_attn_by_inverse_layer_idx", False):
            self.scale /= index + 1
        self.Wqkv = nn.Linear(width, (self.heads + 2 * self.kv_heads) * self.dim,
                             bias=global_cfg.get("qkv_proj_bias", True))
        self.out_proj = nn.Linear(width, width, bias=global_cfg.get("out_proj_bias", True))

    def rotate(self, value, offset):
        if not self.rotary_dim:
            return value
        angles = torch.outer(torch.arange(offset, offset + value.shape[2], device=value.device), self.rotary_emb.inv_freq)
        cos, sin = angles.cos()[None, None], angles.sin()[None, None]
        part, tail = value[..., :self.rotary_dim], value[..., self.rotary_dim:]
        if self.interleaved:
            a, b = part[..., 0::2], part[..., 1::2]
            rotated = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)
        else:
            a, b = part.chunk(2, -1)
            rotated = torch.cat((a * cos - b * sin, a * sin + b * cos), -1)
        return torch.cat((rotated, tail), -1)

    def forward(self, x, state, offset):
        b, length, _ = x.shape
        q, k, v = self.Wqkv(x).split((self.heads * self.dim, self.kv_heads * self.dim, self.kv_heads * self.dim), -1)
        q = self.rotate(q.reshape(b, length, self.heads, self.dim).transpose(1, 2), offset)
        k = self.rotate(k.reshape(b, length, self.kv_heads, self.dim).transpose(1, 2), offset)
        v = v.reshape(b, length, self.kv_heads, self.dim).transpose(1, 2)
        if state is not None:
            k, v = torch.cat((state[0], k), 2), torch.cat((state[1], v), 2)
        start = offset + length - k.shape[2]
        query_positions = torch.arange(offset, offset + length, device=x.device)[:, None]
        key_positions = torch.arange(start, offset + length, device=x.device)[None, :]
        allowed = key_positions <= query_positions
        # The author's FlashAttention window is (configured_window // 2, 0).
        if self.window != -1:
            allowed &= key_positions >= query_positions - self.window
        repeats = self.heads // self.kv_heads
        value = F.scaled_dot_product_attention(q, k.repeat_interleave(repeats, 1),
            v.repeat_interleave(repeats, 1), attn_mask=allowed, scale=self.scale)
        keep = k.shape[2] if self.window == -1 else min(k.shape[2], self.window + 1)
        return self.out_proj(value.transpose(1, 2).reshape(b, length, -1)), (k[:, :, -keep:], v[:, :, -keep:])


class GatedMLP(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        if cfg.get("activation_function", "swiglu") != "swiglu" or cfg.get("mlp_type", "base") != "base":
            raise ValueError("Based adapter currently targets released base SwiGLU checkpoints")
        hidden = cfg.get("n_inner") or int(8 * width / 3)
        hidden = math.ceil(hidden / 256) * 256
        self.fc1 = nn.Linear(width, 2 * hidden, bias=cfg.get("mlp_fc1_bias", True))
        self.fc2 = nn.Linear(hidden, width, bias=cfg.get("mlp_fc2_bias", True))

    def forward(self, x):
        value, gate = self.fc1(x).chunk(2, -1)
        return self.fc2(value * F.silu(gate))


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.get("parallel_block") or not cfg.get("prenorm", True) or cfg.get("fixed_decay") or cfg.get("word_embed_proj_dim"):
            raise ValueError("Unsupported Based block layout")
        width, layers = cfg["n_embd"], cfg["n_layer"]
        vocab = math.ceil(cfg["vocab_size"] / cfg.get("pad_vocab_size_multiple", 1)) * cfg.get("pad_vocab_size_multiple", 1)
        self.config = SimpleNamespace(**{**cfg, "model_type": "based"})
        self.transformer = nn.Module()
        self.transformer.embeddings = nn.Module()
        self.transformer.embeddings.word_embeddings = nn.Embedding(vocab, width)
        positions = cfg.get("max_position_embeddings", cfg.get("n_positions", 0))
        if positions:
            self.transformer.embeddings.position_embeddings = nn.Embedding(positions, width)
        norm = lambda: RMSNorm(width, cfg.get("layer_norm_epsilon", 1e-5)) if cfg.get("rms_norm", False) else nn.LayerNorm(width, eps=cfg.get("layer_norm_epsilon", 1e-5))
        blocks = []
        for index in range(layers):
            mixer = cfg.get("mixer")
            if index in cfg.get("alt_mixer_layers", []):
                mixer = cfg.get("alt_mixer")
            if index in cfg.get("alt_mixer_2_layers", []):
                mixer = cfg.get("alt_mixer_2")
            kind = (mixer or {}).get("_target_", "").rsplit(".", 1)[-1]
            if kind == "BaseConv":
                module = BaseConv(width, mixer)
            elif kind == "LinearAttention":
                module = LinearAttention(width, mixer)
            elif kind in ("SlidingAttention", ""):
                module = SlidingAttention(width, mixer or {}, cfg, index)
            else:
                raise ValueError(f"Unsupported Based mixer: {kind}")
            block = nn.Module()
            block.norm1, block.norm2, block.mixer, block.mlp = norm(), norm(), module, GatedMLP(width, cfg)
            blocks.append(block)
        self.transformer.layers = nn.ModuleList(blocks)
        self.transformer.ln_f = norm()
        self.lm_head = nn.Linear(width, vocab, bias=cfg.get("lm_head_bias", False))
        if cfg.get("tie_word_embeddings", True):
            self.lm_head.weight = self.transformer.embeddings.word_embeddings.weight


def load_model(path, device="cpu"):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    model = Model(cfg)
    if (path / "model.safetensors").is_file():
        from safetensors.torch import load_file
        weights = load_file(path / "model.safetensors")
    else:
        weights = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), model.config


def forward_tokens(model, input_ids, state=None):
    if input_ids.ndim != 2 or not input_ids.shape[1]:
        raise ValueError("Expected [batch, nonempty sequence] token IDs")
    offset, old = (0, [None] * len(model.transformer.layers)) if state is None else state
    input_ids = input_ids.to(model.lm_head.weight.device)
    with torch.inference_mode():
        x = model.transformer.embeddings.word_embeddings(input_ids)
        if hasattr(model.transformer.embeddings, "position_embeddings"):
            x = x + model.transformer.embeddings.position_embeddings(torch.arange(offset, offset + x.shape[1], device=x.device))
        new = []
        for block, previous in zip(model.transformer.layers, old):
            value, next_state = block.mixer(block.norm1(x), previous, offset)
            x = x + value
            x = x + block.mlp(block.norm2(x))
            new.append(next_state)
        return model.lm_head(model.transformer.ln_f(x)), (offset + input_ids.shape[1], new)
