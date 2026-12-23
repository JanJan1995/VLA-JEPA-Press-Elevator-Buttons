"""CPU regression tests: python -m unittest discover -s tests -p 'test_vjepa*.py'."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from starVLA.model.modules.world_model.vj2_predictor import VisionTransformerPredictorAC
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils


def small_predictor(size):
    # Preserve production external width/token geometry; use one narrow block for CPU tests.
    return VisionTransformerPredictorAC(
        img_size=(size, size), patch_size=16, num_frames=2, tubelet_size=1,
        embed_dim=2048, action_embed_dim=2048, predictor_embed_dim=64,
        depth=1, num_heads=4, num_add_tokens=8,
    )


class PredictorMigrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_both_spatial_grids_forward_backward_and_finite_loss(self):
        for size, count in ((256, 256), (384, 576)):
            with self.subTest(size=size):
                model = small_predictor(size)
                x = torch.randn(1, count, 2048, requires_grad=True)
                actions = torch.randn(1, 8, 2048, requires_grad=True)
                out = model(x, actions)
                self.assertEqual(tuple(out.shape), (1, count, 2048))
                loss = (out - torch.randn_like(out)).abs().mean()
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for value in (x.grad, actions.grad, model.predictor_embed.weight.grad):
                    self.assertIsNotNone(value)
                    self.assertTrue(torch.isfinite(value).all())
                self.assertEqual(tuple(model.attn_mask.shape), (2 * (count + 8),) * 2)
                self.assertFalse(model.attn_mask[:count + 8, count + 8:].any())

    def test_384_bfloat16_forward_backward_is_finite(self):
        model = small_predictor(384)
        x = torch.randn(1, 576, 2048, requires_grad=True)
        actions = torch.randn(1, 8, 2048, requires_grad=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            output = model(x, actions)
        self.assertEqual(tuple(output.shape), (1, 576, 2048))
        self.assertTrue(torch.isfinite(output).all())
        loss = output.float().abs().mean()
        loss.backward()
        for value in (x.grad, actions.grad, model.predictor_embed.weight.grad):
            self.assertIsNotNone(value)
            self.assertTrue(torch.isfinite(value).all())

    def test_resolution_change_strict_load_preserves_new_geometry(self):
        old, new = small_predictor(256), small_predictor(384)
        result = new.load_state_dict(old.state_dict(), strict=True)
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])
        self.assertEqual(new.grid_height, 24)
        self.assertEqual(tuple(new.attn_mask.shape), (1168, 1168))
        self.assertNotIn('attn_mask', new.state_dict())

    def test_strict_load_rejects_missing_parameter(self):
        model = small_predictor(384)
        state = model.state_dict()
        del state['action_encoder.weight']
        with self.assertRaises(RuntimeError):
            model.load_state_dict(state, strict=True)


class CheckpointSelectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'model.pt'
        self.rank = patch('starVLA.training.trainer_utils.trainer_tools.dist.get_rank', return_value=0)
        self.rank.start()
        self.addCleanup(self.rank.stop)

    def model(self, family):
        model = nn.Module()
        model.vj_encoder = nn.Linear(3, 3)
        model.vj_encoder.config = SimpleNamespace(model_type=family)
        model.vj_predictor = nn.Linear(3, 3)
        return model

    def save_old(self):
        old = self.model('vjepa2')
        with torch.no_grad():
            for param in old.parameters():
                param.fill_(7)
        torch.save(old.state_dict(), self.path)
        return old

    def test_20_reloads_both_modules(self):
        old = self.save_old()
        new = self.model('vjepa2')
        TrainerUtils.load_pretrained_backbones(new, str(self.path), 'vj_encoder,vj_predictor')
        for key, tensor in new.state_dict().items():
            torch.testing.assert_close(tensor, old.state_dict()[key])

    def test_21_predictor_only_does_not_overwrite_encoder(self):
        old = self.save_old()
        new = self.model('vjepa21')
        encoder_before = {k: v.clone() for k, v in new.vj_encoder.state_dict().items()}
        TrainerUtils.load_pretrained_backbones(new, str(self.path), 'vj_predictor')
        for key, tensor in new.vj_encoder.state_dict().items():
            torch.testing.assert_close(tensor, encoder_before[key])
        for key, tensor in new.vj_predictor.state_dict().items():
            torch.testing.assert_close(tensor, old.vj_predictor.state_dict()[key])

    def test_partial_predictor_still_uses_strict_loading(self):
        self.save_old()
        state = torch.load(self.path, weights_only=True)
        del state['vj_predictor.bias']
        torch.save(state, self.path)
        with self.assertRaises(RuntimeError):
            TrainerUtils.load_pretrained_backbones(self.model('vjepa21'), str(self.path), 'vj_predictor')

    def test_21_incompatible_encoder_rejected_before_any_parameter_overwrite(self):
        self.save_old()
        state = torch.load(self.path, weights_only=True)
        state['vj_encoder.legacy_only'] = torch.zeros(1)
        torch.save(state, self.path)
        for reload_modules in ('vj_encoder,vj_predictor', None):
            with self.subTest(reload_modules=reload_modules):
                new = self.model('vjepa21')
                before = {k: v.clone() for k, v in new.state_dict().items()}
                with self.assertRaises((RuntimeError, ValueError)):
                    TrainerUtils.load_pretrained_backbones(new, str(self.path), reload_modules)
                for key, tensor in new.state_dict().items():
                    torch.testing.assert_close(tensor, before[key])

    def assert_no_change_after_rejected_reload(self, model, modules, message):
        before = {key: value.clone() for key, value in model.state_dict().items()}
        with self.assertRaisesRegex(ValueError, message):
            TrainerUtils.load_pretrained_backbones(model, str(self.path), modules)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key])

    def test_21_missing_predictor_prefix_rejected_before_encoder_load(self):
        self.save_old()
        state = torch.load(self.path, weights_only=True)
        state = {key: value for key, value in state.items() if not key.startswith('vj_predictor.')}
        torch.save(state, self.path)
        for modules in ('vj_predictor', 'vj_encoder,vj_predictor'):
            with self.subTest(modules=modules):
                self.assert_no_change_after_rejected_reload(
                    self.model('vjepa21'), modules, 'no parameters.*vj_predictor',
                )

    def test_21_unknown_module_rejected_before_predictor_load(self):
        self.save_old()
        for modules in ('missing', 'vj_predictor,missing', 'vj_predictor,missing.child'):
            with self.subTest(modules=modules):
                self.assert_no_change_after_rejected_reload(
                    self.model('vjepa21'), modules, 'module does not exist',
                )

    def test_21_blank_module_list_rejected_without_mutation(self):
        self.save_old()
        for modules in (' ', ', ,', ' , '):
            with self.subTest(modules=modules):
                self.assert_no_change_after_rejected_reload(
                    self.model('vjepa21'), modules, 'at least one module path',
                )

    def test_20_missing_prefix_and_unknown_module_keep_legacy_behavior(self):
        old = self.save_old()
        state = old.state_dict()
        state = {key: value for key, value in state.items() if not key.startswith('vj_encoder.')}
        torch.save(state, self.path)
        model = self.model('vjepa2')
        encoder_before = {key: value.clone() for key, value in model.vj_encoder.state_dict().items()}
        TrainerUtils.load_pretrained_backbones(model, str(self.path), 'missing,vj_encoder,vj_predictor')
        for key, value in model.vj_encoder.state_dict().items():
            torch.testing.assert_close(value, encoder_before[key])
        for key, value in model.vj_predictor.state_dict().items():
            torch.testing.assert_close(value, old.vj_predictor.state_dict()[key])

    def test_21_matching_full_checkpoint_resume_allowed(self):
        old = self.model('vjepa21')
        torch.save(old.state_dict(), self.path)
        new = self.model('vjepa21')
        TrainerUtils.load_pretrained_backbones(new, str(self.path), None)
        for key, tensor in new.state_dict().items():
            torch.testing.assert_close(tensor, old.state_dict()[key])


if __name__ == '__main__':
    unittest.main()
