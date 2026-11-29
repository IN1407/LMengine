import importlib
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from littlebit_runtime.yoco_backend import YOCO, YOCOArgs, forward_tokens, load_model


def reference_with_cpu_kernels():
    """Import actual author decoder with CPU substitutes for optional kernels."""
    root = Path(__file__).resolve().parents[1] / 'research/unilm/YOCO/yoco/models/decoder'
    if not (root / 'yoco.py').is_file():
        raise unittest.SkipTest('YOCO reference checkout is missing')
    modules = {}
    def module(name, path=None):
        obj = types.ModuleType(name)
        if path is not None:
            obj.__path__ = [str(path)]
        modules[name] = obj
        return obj
    module('yoco_reference', root)
    module('yoco_reference.kernel', root / 'kernel')
    fairscale = module('fairscale'); fairscale.__path__ = []
    module('fairscale.nn').checkpoint_wrapper = lambda x: x
    for name in ('fairseq', 'fairseq.model_parallel', 'fairseq.model_parallel.megatron'):
        module(name).__path__ = []
    mpu = module('fairseq.model_parallel.megatron.mpu')
    class Linear(nn.Linear):
        def __init__(self, in_features, out_features, bias=False, **kwargs):
            super().__init__(in_features, out_features, bias=bias)
    class Embedding(nn.Embedding):
        def __init__(self, num_embeddings, embedding_dim, _padding, **kwargs):
            super().__init__(num_embeddings, embedding_dim)
    mpu.ColumnParallelLinear = mpu.RowParallelLinear = Linear
    mpu.VocabParallelEmbedding = Embedding
    mpu.copy_to_model_parallel_region = lambda x: x
    rotary = module('yoco_reference.kernel.rotary')
    def apply_rotary(x, cos, sin, interleaved=False):
        assert interleaved
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a * cos[None, :, None] - b * sin[None, :, None],
                            a * sin[None, :, None] + b * cos[None, :, None]), -1).flatten(-2)
    rotary.apply_rotary_emb = apply_rotary
    module('yoco_reference.kernel.swiglu').swiglu = lambda x, y: F.silu(x) * y
    retention = module('yoco_reference.kernel.gate_recurrent')
    def chunk(q, k, v, g, chunk_size=256, last_hidden_state=None):
        n = q.shape[-2]
        logdecay = g.float().cumsum(-1)
        decay = (logdecay.unsqueeze(-1) - logdecay.unsqueeze(-2)).exp()
        decay = decay * torch.ones(n, n, device=q.device).tril()
        out = ((q @ k.transpose(-1, -2)) * q.shape[-1] ** -.5 * decay) @ v
        if last_hidden_state is not None:
            out += (q @ last_hidden_state) * logdecay.exp().unsqueeze(-1)
        return out
    def recurrent(q, k, v, g, state):
        kv = k.transpose(-1, -2) * v * q.shape[-1] ** -.5
        if 'last_hidden_state' in state:
            kv = kv + state['last_hidden_state'] * g.exp().unsqueeze(-1)
        state['last_hidden_state'] = kv
        return q @ kv
    retention.chunk_gate_retention = chunk
    retention.recurrent_gate_retention = recurrent
    flash = module('flash_attn')
    def flash_attention(q, k, v, causal=True, window_size=(-1, -1)):
        k = k.repeat_interleave(q.shape[2] // k.shape[2], 2)
        v = v.repeat_interleave(q.shape[2] // v.shape[2], 2)
        qpos = torch.arange(k.shape[1] - q.shape[1], k.shape[1])[:, None]
        kpos = torch.arange(k.shape[1])[None, :]
        mask = kpos <= qpos
        if window_size[0] >= 0:
            mask &= kpos >= qpos - window_size[0]
        return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask).transpose(1, 2)
    flash.flash_attn_func = flash_attention
    return modules


class YOCOTest(unittest.TestCase):
    def options(self, window=None):
        return dict(dim=16, n_layers=4, hidden_dim=32, n_self_heads=2, n_attn_heads=4,
                    n_attn_kv_heads=2, vocab_size=31, max_seq_len=512, max_batch_size=1,
                    sliding_window=window)

    def test_author_reference_and_checkpoint(self):
        for window in (None, 3):
            with self.subTest(window=window):
                options = self.options(window)
                torch.manual_seed(2)
                model = YOCO(YOCOArgs(**options)).eval()
                ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
                with tempfile.TemporaryDirectory() as directory:
                    p = Path(directory)
                    (p / 'config.json').write_text(json.dumps({'model_type': 'yoco', **options}))
                    torch.save(model.state_dict(), p / 'pytorch_model.bin')
                    model, _ = load_model(p)
                    (p / 'params.json').write_text(json.dumps(options))
                    (p / 'config.json').unlink()
                    (p / 'pytorch_model.bin').rename(p / 'checkpoint.pth')
                    model, _ = load_model(p)
                    whole, full_state = forward_tokens(model, ids)
                    first, state = forward_tokens(model, ids[:, :3])
                    rest, state = forward_tokens(model, ids[:, 3:], state)
                    torch.testing.assert_close(torch.cat((first, rest), 1), whole, atol=1e-5, rtol=1e-5)
                    self.assertEqual(state['cross']['prev_key'].shape, (1, 6, 2, 4))
                    self.assertEqual(state['offset'], 6)
                    # Load the same strict checkpoint into the actual author model.
                    injected = reference_with_cpu_kernels()
                    with patch.dict(sys.modules, injected):
                        reference = importlib.import_module('yoco_reference.yoco')
                        author = reference.YOCO(reference.YOCOArgs(**options)).eval()
                        author.load_state_dict(model.state_dict(), strict=True)
                        with torch.no_grad():
                            expected, _ = author(ids, incremental_state=None, is_prefilling=False)
                        torch.testing.assert_close(whole, expected, atol=1e-5, rtol=1e-5)
                        author_state = {}
                        with torch.no_grad():
                            prompt, _ = author(ids[:, :3], start_pos=0, incremental_state=author_state, is_prefilling=True)
                            decode, _ = author(ids[:, 3:4], start_pos=3, incremental_state=author_state, is_prefilling=False)
                        torch.testing.assert_close(first, prompt, atol=1e-5, rtol=1e-5)
                        torch.testing.assert_close(rest[:, :1], decode, atol=1e-5, rtol=1e-5)
                    for name in list(sys.modules):
                        if name.startswith('yoco_reference.'):
                            del sys.modules[name]


if __name__ == '__main__':
    unittest.main()
