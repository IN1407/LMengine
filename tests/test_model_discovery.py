"""Regression checks for manually installed checkpoints and generic HF loading."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from littlebit_runtime import web
from littlebit_runtime.model_discovery import complete_weights


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def model(self, name, config):
        path = self.root / name
        path.mkdir()
        (path / 'config.json').write_text(json.dumps(config))
        (path / 'model.safetensors').touch()
        return path

    def test_dense_unknown_and_malformed_are_all_visible(self):
        self.model('dense', {'model_type': 'llama'})
        self.model('unknown', {'model_type': 'not_installed'})
        self.model('bad', [])
        models = web.discover(self.root, 'cpu')
        self.assertTrue(models['transformers/dense'].available)
        self.assertEqual(models['transformers/dense'].backend, 'hf-cpu')
        self.assertIn('No installed', models['transformers/unknown'].reason)
        self.assertIn('Invalid config', models['transformers/bad'].reason)
        engine = web.Engine(self.root, 'cpu', 256)
        with self.assertRaisesRegex(ValueError, 'No installed'):
            engine.select(models['transformers/unknown'])

    def test_missing_shards_disable_then_recover(self):
        path = self.model('split', {'model_type': 'llama'})
        (path / 'model.safetensors').unlink()
        (path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'a': 'one.safetensors'}}))
        self.assertFalse(web.discover(self.root, 'cpu')['transformers/split'].available)
        (path / 'one.safetensors').touch()
        self.assertTrue(web.discover(self.root, 'cpu')['transformers/split'].available)
        (path / 'model.safetensors.index.json').write_text('{"weight_map":{"a":"../outside"}}')
        self.assertIsNotNone(complete_weights(path))

    def test_rescan_finds_manual_copy(self):
        engine = web.Engine(self.root, 'cpu', 256)
        self.model('added', {'model_type': 'llama'})
        engine._last_scan = 0
        self.assertIn('transformers/added', {m['id'] for m in engine.status()['models']})

    def test_mlx_shards_remain_available_and_custom_is_not_generic(self):
        path = self.model('mlx', {'quantization': {'bits': 4, 'group_size': 64}})
        (path / 'model.safetensors').unlink()
        (path / 'model-00001-of-00002.safetensors').touch()
        (path / 'model-00002-of-00002.safetensors').touch()
        custom = self.model('custom', {'model_type': 'llama'})
        (custom / 'coconut_config.json').write_text('{"latent_steps":6}')
        with patch.object(web.platform, 'system', return_value='Darwin'), patch.object(web.platform, 'machine', return_value='arm64'), patch.object(web.importlib.util, 'find_spec', return_value=object()):
            models = web.discover(self.root, 'metal')
        self.assertTrue(models['mlx/mlx'].available)
        self.assertFalse(models['transformers/custom'].available)

    def test_missing_first_gguf_shard_and_missing_config_are_visible(self):
        (self.root / 'split-00002-of-00003.gguf').touch()
        (self.root / 'split-00003-of-00003.gguf').touch()
        orphan = self.root / 'orphan'
        orphan.mkdir()
        (orphan / 'model.safetensors').touch()
        models = web.discover(self.root, 'cpu')
        self.assertFalse(models['gguf/split-00002-of-00003.gguf'].available)
        self.assertNotIn('gguf/split-00003-of-00003.gguf', models)
        self.assertIn('Missing config', models['transformers/orphan'].reason)
