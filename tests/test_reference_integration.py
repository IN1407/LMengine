"""Run a real reference worker through the public chat gateway."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, RecurrentGemmaConfig, RecurrentGemmaForCausalLM

from littlebit_runtime import web


class ReferenceIntegrationTest(unittest.TestCase):
    def test_actual_worker_generation_and_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny-recurrent"
            path.mkdir()
            torch.manual_seed(91)
            cfg = RecurrentGemmaConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4, lru_width=32,
                attention_window_size=4, block_types=["recurrent", "attention", "recurrent"])
            RecurrentGemmaForCausalLM(cfg).eval().save_pretrained(path)
            vocab = {"[UNK]": 0, "[EOS]": 1, "user": 2, "assistant": 3, ":": 4, "Hello": 5}
            vocab.update({f"token{i}": i for i in range(6, 32)})
            tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
            tokenizer.pre_tokenizer = Whitespace()
            PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", eos_token="[EOS]").save_pretrained(path)
            engine = web.Engine(Path(directory), "cpu", 64)
            self.assertEqual(list(engine.library), ["reference/tiny-recurrent"])
            with ThreadingHTTPServer(("127.0.0.1", 0), web.Handler) as server:
                server.engine = engine
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                conn = HTTPConnection("127.0.0.1", server.server_port, timeout=60)
                try:
                    payload = {"model": "reference/tiny-recurrent", "messages": [{"role": "user", "content": "Hello"}],
                               "max_tokens": 3, "temperature": 0, "stream": True}
                    conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    data = response.read()
                    self.assertEqual(response.status, 200, data)
                    self.assertIn(b"[DONE]", data)
                    self.assertIn(b'"completion_tokens":', data)
                    status = engine.status()
                    self.assertEqual(status["status"], "ready")
                    self.assertGreater(status["model_bytes"], 0)
                    self.assertGreater(status["rss_bytes"], 0)
                finally:
                    conn.close()
                    engine.shutdown()
                    server.shutdown()
                    thread.join()
