import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from littlebit_runtime.stripedhyena_backend import TorchMHA, build_model, forward_tokens, load_model


def tiny_config():
    return dict(model_type='stripedhyena', vocab_size=32, hidden_size=16, num_filters=16,
                attn_layer_idxs=[1], hyena_layer_idxs=[0], num_layers=2,
                short_filter_length=3, num_attention_heads=4, short_filter_bias=True,
                eps=1e-5, state_size=2, rotary_emb_base=10000, proj_groups=2,
                hyena_filter_groups=1, column_split_hyena=True, model_parallel_size=1,
                tie_embeddings=False, inner_mlp_size=32, mha_out_proj_bias=False,
                qkv_proj_bias=False, max_seqlen=128, max_batch_size=1, final_norm=True,
                use_flash_rmsnorm=True, prefill_style='fft')


class StripedHyenaTest(unittest.TestCase):
    def test_grouped_attention_against_explicit_causal_softmax(self):
        torch.manual_seed(7)
        layer = TorchMHA(16, 4, 2, 4, False, 10000., True, 0, False, False).eval()
        x = torch.randn(2, 5, 16)
        q, k, v = layer.Wqkv(x).split((16, 8, 8), -1)
        q = layer.rotary_emb(q.view(2, 5, 4, 4), 0).transpose(1, 2)
        k = layer.rotary_emb(k.view(2, 5, 2, 4), 0).repeat_interleave(2, 2).transpose(1, 2)
        v = v.view(2, 5, 2, 4).repeat_interleave(2, 2).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / 2
        mask = torch.ones(5, 5, dtype=torch.bool).tril()
        expected = layer.out_proj((scores.masked_fill(~mask, float('-inf')).softmax(-1) @ v)
                                  .transpose(1, 2).reshape(2, 5, 16))
        torch.testing.assert_close(layer(x), expected, atol=1e-6, rtol=1e-5)

    def test_full_model_checkpoint_and_recurrence(self):
        torch.manual_seed(9)
        try:
            original = build_model(tiny_config()).eval()
        except RuntimeError as exc:
            if 'requires the einops package' in str(exc):
                self.skipTest(str(exc))
            raise
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'config.json').write_text(json.dumps(tiny_config()))
            torch.save(original.state_dict(), path / 'pytorch_model.bin')
            model, _ = load_model(path)
            with torch.no_grad():
                expected, _ = model(ids)
            first, state = forward_tokens(model, ids[:, :2])
            rest, state = forward_tokens(model, ids[:, 2:], state)
            torch.testing.assert_close(torch.cat((first, rest), 1), expected, atol=2e-5, rtol=1e-5)
            self.assertEqual(state['mha'].seqlen_offset, 6)
            with torch.no_grad():
                fft_state = model.initialize_inference_params()
                fft, fft_state = model(ids[:, :4], inference_params_dict=fft_state)
                rec, recurrent_state = forward_tokens(model, ids[:, :4])
                torch.testing.assert_close(fft, rec, atol=2e-5, rtol=1e-5)
                fft_state['mha'].seqlen_offset = 4
                a, _ = model(ids[:, 4:5], inference_params_dict=fft_state)
                b, _ = model(ids[:, 4:5], inference_params_dict=recurrent_state)
                torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
