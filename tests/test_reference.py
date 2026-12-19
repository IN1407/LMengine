"""Exercise reference sampling, tokenizer streaming and HTTP transport."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import threading
import unittest

import torch

from littlebit_runtime.reference import ReferenceEngine, ReferenceHandler, stream_tokens, encode_messages


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))


class Backend:
    @staticmethod
    def forward_tokens(model, input_ids, state=None):
        state = (state or 0) + input_ids.shape[1]
        logits = torch.full((*input_ids.shape, 4), -100.)
        logits[..., state % 4] = 100.
        return logits, state


class Tokenizer:
    chat_template = None
    eos_token_id = 0

    def encode(self, text, add_special_tokens=True):
        return [1, 2]

    def decode(self, ids, skip_special_tokens=True, **kwargs):
        return "".join("ABCD"[i] for i in ids if i != 0)


class ReferenceTest(unittest.TestCase):
    def test_no_output_cap_past_default_context_and_reply_size(self):
        class LongPrompt(Tokenizer):
            def encode(self, text, add_special_tokens=True):
                return [1] * 4200

        class LongReply(ReferenceEngine):
            def generate(self, ids, *, max_tokens, **kwargs):
                yield from ([2] * 600 + [0])[:max_tokens]

        engine = LongReply(None, None, LongPrompt(), "test", ctx=8192)
        request = {"messages": [{"role": "user", "content": "hello"}], "overflow_policy": "truncate"}
        for cap, expected, reason in ((-1, 601, "stop"), (512, 512, "length")):
            final = list(engine.reply(dict(request, max_tokens=cap)))[-1]
            self.assertEqual(final["usage"]["prompt_tokens"], 4200)
            self.assertEqual(final["usage"]["completion_tokens"], expected)
            self.assertEqual(final["choices"][0]["finish_reason"], reason)

    def test_chat_template_returns_token_ids_with_current_transformers(self):
        from tokenizers import Tokenizer as NativeTokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast
        native = NativeTokenizer(WordLevel({"[UNK]": 0, "Hello": 1}, unk_token="[UNK]"))
        native.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=native, unk_token="[UNK]",
            chat_template="{{ messages[0]['content'] }}")
        self.assertEqual(encode_messages(tokenizer, [{"role": "user", "content": "Hello"}]), [1])

    def test_system_template_and_raw_trace_keep_eos_separate_from_display(self):
        class RawTokenizer(Tokenizer):
            chat_template = "custom"
            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                return [1, 2]
            def decode(self, ids, skip_special_tokens=True, **kwargs):
                return "".join("ABCD"[i] if i else ("" if skip_special_tokens else "<eos>") for i in ids)
        tokenizer = RawTokenizer()
        engine = ReferenceEngine(ToyModel(), Backend, tokenizer, "test", 32)
        messages = [{"role": "system", "content": "Be concise"}, {"role": "user", "content": "Hi"}]
        chunks = list(engine.reply({"messages": messages, "max_tokens": 8, "include_raw": True}))
        self.assertEqual(tokenizer.messages, messages)
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks), "CD")
        self.assertEqual(chunks[-1]["raw"]["response"], "CD<eos>")
        self.assertEqual(chunks[-1]["raw"]["response_token_ids"], [2, 3, 0])
        self.assertEqual(chunks[-1]["raw"]["prompt_token_ids"], [1, 2])

    def test_template_rejecting_system_role_returns_clear_error(self):
        from jinja2 import TemplateError
        class StrictTokenizer(Tokenizer):
            chat_template = "strict"
            def apply_chat_template(self, messages, **kwargs):
                raise TemplateError("System role is unsupported")
        with self.assertRaisesRegex(ValueError, "chat template rejected.*System role"):
            encode_messages(StrictTokenizer(), [{"role": "system", "content": "Hello"}])

    def test_state_and_stop(self):
        model = ToyModel()
        ids = torch.tensor([[1, 2]])
        expected = [2, 3, 0]
        for temperature in (0., .5):
            self.assertEqual(list(stream_tokens(model, Backend, ids, max_tokens=8,
                temperature=temperature, top_p=.8, eos_token_ids=(0,))), expected)
        self.assertEqual(list(stream_tokens(model, Backend, ids, max_tokens=8, eos_token_ids=(0,))), expected)

    def test_stream_retains_complete_prefix_and_flushes_incomplete_suffix(self):
        class BytesTokenizer(Tokenizer):
            def decode(self, ids, skip_special_tokens=True, **kwargs):
                if len(ids) == 1:
                    return 'prefix\ufffd'
                return 'prefix€' if ids[1] != 0 else 'prefix\ufffd'
        class FixedBackend:
            @staticmethod
            def forward_tokens(model, input_ids, state=None):
                logits = torch.full((*input_ids.shape, 4), -100.)
                logits[..., 2 if state is None else 0] = 100.
                return logits, 1
        engine = ReferenceEngine(ToyModel(), FixedBackend, BytesTokenizer(), 'test', 32)
        body = {'messages': [{'role': 'user', 'content': 'hello'}], 'max_tokens': 3}
        chunks = list(engine.reply(body))
        self.assertEqual(chunks[0]['choices'][0]['delta']['content'], 'prefix')
        self.assertEqual(''.join(c['choices'][0]['delta'].get('content', '') for c in chunks), 'prefix\ufffd')
        self.assertEqual(chunks[-1]['choices'][0]['finish_reason'], 'stop')
        self.assertEqual(chunks[-1]['usage']['completion_tokens'], 2)

    def test_rejects_invalid_sampling_and_scores(self):
        for kwargs in ({'temperature': True}, {'temperature': '1'}, {'temperature': float('nan')},
                       {'temperature': 10 ** 400}, {'top_p': False}, {'top_p': 0}, {'max_tokens': True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                list(stream_tokens(ToyModel(), Backend, torch.tensor([[1]]), **kwargs))
        class InvalidBackend:
            @staticmethod
            def forward_tokens(model, input_ids, state=None):
                return torch.tensor([[[float('nan'), 1.]]]), None
        with self.assertRaisesRegex(ValueError, 'invalid token scores'):
            list(stream_tokens(ToyModel(), InvalidBackend, torch.tensor([[1]])))

    def test_punctuation_does_not_rewrite_an_emitted_space(self):
        from tokenizers import Tokenizer as NativeTokenizer, decoders
        from tokenizers.models import BPE
        from transformers import PreTrainedTokenizerFast
        native = NativeTokenizer(BPE({"Hello": 0, "Ġ": 1, ".": 2, "[EOS]": 3, "[UNK]": 4}, [], unk_token="[UNK]"))
        native.decoder = decoders.ByteLevel()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=native, unk_token="[UNK]", eos_token="[EOS]",
                                            clean_up_tokenization_spaces=True)
        class OrderedBackend:
            @staticmethod
            def forward_tokens(model, ids, state=None):
                next_id = 0 if state is None else state
                logits = torch.full((*ids.shape, 5), -100.)
                logits[..., next_id] = 100.
                return logits, next_id + 1
        engine = ReferenceEngine(ToyModel(), OrderedBackend, tokenizer, "test", 128)
        chunks = list(engine.reply({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4}))
        text = "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks)
        self.assertEqual(text, "Hello .")

    def test_http_stream_nonstream_and_validation(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), ReferenceHandler)
        server.engine = ReferenceEngine(ToyModel(), Backend, Tokenizer(), "test", 32)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        request = {"model": "test", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 8}
        def call(path, payload=None):
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            self.addCleanup(conn.close)
            conn.request("GET" if payload is None else "POST", path, body=json.dumps(payload) if payload is not None else None)
            response = conn.getresponse()
            return response.status, response.read()
        self.assertEqual(call("/health")[0], 200)
        status, data = call("/v1/chat/completions", request)
        self.assertEqual(status, 200)
        body = json.loads(data)
        self.assertEqual(body["choices"][0]["message"]["content"], "CD")
        self.assertEqual(body["usage"]["completion_tokens"], 3)
        status, data = call("/v1/chat/completions", {**request, "stream": True})
        self.assertEqual(status, 200)
        self.assertIn(b"[DONE]", data)
        self.assertEqual(call("/v1/chat/completions", {**request, "max_tokens": 100})[0], 400)
        self.assertEqual(call("/v1/chat/completions", {**request, "model": "other"})[0], 400)
        for key, value in [('temperature', True), ('top_p', 'bad'), ('temperature', None), ('top_p', 0)]:
            status, data = call('/v1/chat/completions', {**request, key: value, 'stream': True})
            self.assertEqual(status, 400)
            self.assertIn('error', json.loads(data))
        conn = HTTPConnection('127.0.0.1', server.server_port, timeout=5)
        self.addCleanup(conn.close)
        conn.request('POST', '/v1/chat/completions', body='{invalid')
        response = conn.getresponse()
        self.assertEqual(response.status, 400)
        response.read()
        self.assertEqual(call('/v1/chat/completions', request)[0], 200)
