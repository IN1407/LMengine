"""CPU reference bridge for the standalone Together StripedHyena checkpoint.

The author implementation supplies the Hyena blocks and filter recurrence;
attention and fused RMSNorm are evaluated here using ordinary PyTorch.
"""
from __future__ import annotations

import importlib
import json
import sys
import threading
from pathlib import Path

import torch
import torch.nn.functional as F

_SOURCE = Path(__file__).resolve().parent.parent / 'research' / 'stripedhyena'
_BUILD_LOCK = threading.Lock()


class Rotary(torch.nn.Module):
    def __init__(self, dimension, base):
        super().__init__()
        self.register_buffer('inv_freq', 1.0 / (base ** (torch.arange(0, dimension, 2).float() / dimension)))

    def forward(self, x, offset):
        positions = torch.arange(offset, offset + x.shape[1], device=x.device, dtype=self.inv_freq.dtype)
        phase = torch.outer(positions, self.inv_freq.to(x.device))
        cos, sin = phase.cos()[None, :, None, :].to(x.dtype), phase.sin()[None, :, None, :].to(x.dtype)
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class TorchMHA(torch.nn.Module):
    """FlashAttention MHA's grouped QKV layout and non-interleaved RoPE."""
    def __init__(self, embed_dim, num_heads, num_heads_kv, rotary_emb_dim, qkv_proj_bias,
                 rotary_emb_base, causal, layer_idx, out_proj_bias, use_flash_attn):
        super().__init__()
        if not causal or rotary_emb_dim != embed_dim // num_heads or num_heads % num_heads_kv:
            raise ValueError('Unsupported StripedHyena attention configuration')
        self.num_heads, self.num_heads_kv = num_heads, num_heads_kv
        self.head_dim, self.layer_idx = embed_dim // num_heads, layer_idx
        self.Wqkv = torch.nn.Linear(embed_dim, (num_heads + 2 * num_heads_kv) * self.head_dim, bias=qkv_proj_bias)
        self.out_proj = torch.nn.Linear(embed_dim, embed_dim, bias=out_proj_bias)
        self.rotary_emb = Rotary(rotary_emb_dim, rotary_emb_base)

    def forward(self, x, inference_params=None):
        b, length, _ = x.shape
        qwidth, kvwidth = self.num_heads * self.head_dim, self.num_heads_kv * self.head_dim
        q, k, v = self.Wqkv(x).split((qwidth, kvwidth, kvwidth), dim=-1)
        q = q.reshape(b, length, self.num_heads, self.head_dim)
        k = k.reshape(b, length, self.num_heads_kv, self.head_dim)
        v = v.reshape(b, length, self.num_heads_kv, self.head_dim)
        offset = 0 if inference_params is None else inference_params.seqlen_offset
        q, k = self.rotary_emb(q, offset), self.rotary_emb(k, offset)
        if inference_params is not None:
            cache = inference_params.key_value_memory_dict
            if self.layer_idx in cache:
                previous_k, previous_v = cache[self.layer_idx]
                k, v = torch.cat((previous_k, k), 1), torch.cat((previous_v, v), 1)
            cache[self.layer_idx] = (k, v)
        k, v = k.repeat_interleave(self.num_heads // self.num_heads_kv, 2), v.repeat_interleave(self.num_heads // self.num_heads_kv, 2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        query_pos = torch.arange(offset, offset + length, device=x.device)[:, None]
        key_pos = torch.arange(k.shape[2], device=x.device)[None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_pos <= query_pos)
        return self.out_proj(out.transpose(1, 2).reshape(b, length, -1))


class TorchFusedRMSNorm(torch.nn.Module):
    """Equivalent to flash-attn's fused RMSNorm, including epsilon placement."""
    def __init__(self, config):
        super().__init__()
        self.eps = config.eps
        self.scale = torch.nn.Parameter(torch.ones(config.hidden_size, dtype=config.params_dtype))

    def forward(self, x):
        original_dtype = x.dtype
        normalized = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + self.eps)
        return (normalized.to(original_dtype) * self.scale).to(original_dtype)


def _reference():
    if not (_SOURCE / 'stripedhyena' / 'model.py').is_file():
        raise RuntimeError(f'StripedHyena reference missing at {_SOURCE}')
    sys.path.insert(0, str(_SOURCE))
    try:
        try:
            module = importlib.import_module('stripedhyena.model')
            util = importlib.import_module('stripedhyena.utils')
        except ImportError as exc:
            raise RuntimeError('StripedHyena requires the einops package') from exc
        return module, util.dotdict
    finally:
        sys.path.remove(str(_SOURCE))


def build_model(options):
    """Build the official standalone architecture with a torch attention bridge."""
    module, dotdict = _reference()
    options = dict(options)
    options.pop('model_type', None)
    if options.get('use_interpolated_rotary_pos_emb') or options.get('smeared_gqa'):
        raise ValueError('Interpolated rotary and smeared GQA are not supported')
    fused_norm = options.get('use_flash_rmsnorm', False)
    if not options.get('short_filter_bias', False):
        raise ValueError('The official PyTorch Hyena engine requires short_filter_bias=true')
    options.update(use_flash_attn=False, use_flashfft=False, use_flash_depthwise=False,
                   params_dtype=torch.float32, attn_block_dtype=torch.float32,
                   hyena_block_dtype=torch.float32, mlp_dtype=torch.float32, compile=False,
                   prefill_style='fft')
    with _BUILD_LOCK:
        prior_mha = getattr(module, 'MHA', None)
        prior_norm = module.RMSNorm
        try:
            module.MHA = TorchMHA
            if fused_norm:
                module.RMSNorm = TorchFusedRMSNorm
            return module.StripedHyena(dotdict(options))
        finally:
            module.RMSNorm = prior_norm
            if prior_mha is None:
                del module.MHA
            else:
                module.MHA = prior_mha


def load_model(path, device='cpu'):
    """Load config.json and weights-only standalone pytorch_model.bin strictly."""
    path = Path(path)
    config = json.loads((path / 'config.json').read_text())
    if config.get('model_type') != 'stripedhyena':
        raise ValueError('Expected model_type=stripedhyena')
    model = build_model(config)
    weights = torch.load(path / 'pytorch_model.bin', map_location='cpu', weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), config


def forward_tokens(model, input_ids, state=None):
    if input_ids.ndim != 2 or not input_ids.shape[1]:
        raise ValueError('input_ids must have shape [batch, nonempty sequence]')
    if state is None:
        state = model.initialize_inference_params()
    input_ids = input_ids.to(device=next(model.parameters()).device, dtype=torch.long)
    outputs = []
    with torch.no_grad():
        for token in input_ids.split(1, 1):
            logits, state = model(token, inference_params_dict=state)
            # The reference prefill saves only observed FIR history. Left pad
            # short first prompts before the next recurrent step.
            fir_length = model.config.short_filter_length - 1
            for key, value in state['hyena'].fir_state_dict.items():
                if value.shape[-1] < fir_length:
                    state['hyena'].fir_state_dict[key] = F.pad(value, (fir_length - value.shape[-1], 0))
            state['mha'].seqlen_offset += 1
            state['hyena'].seqlen_offset += 1
            outputs.append(logits)
    return torch.cat(outputs, dim=1), state
