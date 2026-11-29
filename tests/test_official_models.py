"""Tiny author-reference checkpoint and cache parity checks; no downloads."""
import tempfile
import unittest
import json
from pathlib import Path

import torch

from littlebit_runtime.official_models import (
    _retnet_classes, _transformer_xl_module, _ttt_module, based_taylor_attention, forward_tokens, load_model,
)


class OfficialModelsTest(unittest.TestCase):
    def test_based_taylor_operator_against_quadratic_reference(self):
        torch.manual_seed(4)
        q, k = torch.randn(2, 3, 7, 4), torch.randn(2, 3, 7, 4)
        v = torch.randn(2, 3, 7, 5)
        # The unexpanded polynomial is the author's second-order feature map.
        dots = q @ k.transpose(-1, -2) / (q.shape[-1] ** .5)
        weights = torch.tril(1 + dots + dots.square() / 2)
        expected = (weights @ v) / (weights.sum(-1, keepdim=True) + 1e-12)
        first, state = based_taylor_attention(q[:, :, :3], k[:, :, :3], v[:, :, :3])
        rest, _ = based_taylor_attention(q[:, :, 3:], k[:, :, 3:], v[:, :, 3:], state)
        torch.testing.assert_close(torch.cat((first, rest), dim=2), expected, atol=1e-6, rtol=1e-5)

    def test_retnet_official_decoder_state(self):
        try:
            decoder, config_class = _retnet_classes()
        except (RuntimeError, ImportError) as exc:
            self.skipTest(str(exc))
        options = dict(vocab_size=32, decoder_embed_dim=16, decoder_value_embed_dim=16,
                       decoder_ffn_embed_dim=32, decoder_retention_heads=2, decoder_layers=1,
                       dropout=0., activation_dropout=0.)
        torch.manual_seed(3)
        original = decoder(config_class(**options), embed_tokens=torch.nn.Embedding(32, 16)).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'config.json').write_text(json.dumps({'model_type': 'retnet', **options}))
            torch.save(original.state_dict(), path / 'pytorch_model.bin')
            model, _ = load_model(path)
            with torch.no_grad():
                expected, _ = model(ids)
            first, state = forward_tokens(model, ids[:, :2])
            rest, state = forward_tokens(model, ids[:, 2:], state)
            torch.testing.assert_close(torch.cat((first, rest), dim=1), expected, rtol=1e-4, atol=1e-6)
            self.assertEqual(state['offset'], ids.shape[1])

    def test_ttt_checkpoint_and_minibatch_boundary(self):
        module = _ttt_module()
        config = module.TTTConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                                  num_hidden_layers=1, num_attention_heads=2, mini_batch_size=4)
        torch.manual_seed(1)
        original = module.TTTForCausalLM(config).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        with tempfile.TemporaryDirectory() as directory:
            original.save_pretrained(directory)
            model, _ = load_model(directory)
            scores, state = forward_tokens(model, ids[:, :3])
            remaining, state = forward_tokens(model, ids[:, 3:], state)
            with torch.no_grad():
                expected = model(ids, use_cache=False).logits
            torch.testing.assert_close(torch.cat((scores, remaining), dim=1), expected,
                                       rtol=1e-4, atol=1e-6)
            self.assertEqual(state.seqlen_offset, ids.shape[1])

    def test_transformer_xl_adaptive_head_and_memory(self):
        module = _transformer_xl_module()
        torch.manual_seed(2)
        original = module.MemTransformerLM(16, 1, 2, 8, 4, 16, 0., 0., tgt_len=4,
            ext_len=0, mem_len=8, cutoffs=[5, 10], div_val=2, tie_projs=[False] * 3)
        for parameter in original.parameters():
            if parameter.ndim > 1:
                torch.nn.init.normal_(parameter, 0., .1)
            else:
                torch.nn.init.zeros_(parameter)
        original.eval()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            torch.save(original, path)
            with self.assertRaisesRegex(ValueError, 'trust_pickle'):
                load_model(path)
            model, _ = load_model(path, architecture='transformer-xl', trust_pickle=True)
            scores, _ = forward_tokens(model, ids)
            state, pieces = None, []
            for token in ids.split(1, dim=1):
                piece, state = forward_tokens(model, token, state)
                pieces.append(piece)
            torch.testing.assert_close(scores, torch.cat(pieces, dim=1), rtol=1e-4, atol=1e-6)
            with torch.no_grad():
                hidden, _ = model._forward(ids.T, mems=model.init_mems())
                expanded = hidden.reshape(-1, 8).repeat_interleave(16, dim=0)
                targets = torch.arange(16).repeat(ids.numel())
                nll = model.crit(expanded, targets, keep_order=True).view(1, 6, 16)
            torch.testing.assert_close(scores, -nll)
            torch.testing.assert_close(torch.logsumexp(scores, dim=-1), torch.zeros(1, 6), atol=1e-6, rtol=0)


if __name__ == '__main__':
    unittest.main()
