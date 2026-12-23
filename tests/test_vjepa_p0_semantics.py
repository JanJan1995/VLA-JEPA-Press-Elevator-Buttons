"""Semantic P0 tests: sample identity, future isolation, and masked loss inputs."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from starVLA.model.modules.world_model.vjepa_encoder_adapter import VJEPAEncoderAdapter
from starVLA.model.modules.world_model.loss_utils import (
    masked_temporal_mean, masked_world_model_loss, video_pair_validity,
)
from starVLA.model.modules.action_model.GR00T_ActionHeader import FlowmatchingActionHead


class NoncausalEncoder(nn.Module):
    """A deterministic teacher in which every output depends on every input frame."""
    def __init__(self, family):
        super().__init__()
        self.marker = nn.Parameter(torch.zeros(()), requires_grad=False)
        self.config = SimpleNamespace(model_type=family, patch_size=16, tubelet_size=2, hidden_size=1024)
        if family == 'vjepa21':
            self.config.crop_size = 384
        else:
            self.config.image_size = 256
        self.calls = []

    @property
    def device(self):
        return self.marker.device

    def get_vision_features(self, pixel_values_videos):
        x = pixel_values_videos
        if self.config.model_type == 'vjepa21':
            x = x.permute(0, 2, 1, 3, 4)
        self.calls.append(x.shape[1])
        frame_values = x.mean(dim=(2, 3, 4))
        tubelets = frame_values.reshape(x.shape[0], -1, 2).mean(dim=-1)
        # This deliberately reproduces the noncausal attention dependence under test.
        tubelets = tubelets + frame_values.mean(dim=1, keepdim=True)
        size = getattr(self.config, 'image_size', getattr(self.config, 'crop_size', None))
        spatial = (size // 16) ** 2
        return tubelets[:, :, None, None].expand(-1, -1, spatial, 1024).reshape(x.shape[0], -1, 1024)


def passthrough_processor(videos, return_tensors):
    return {'pixel_values_videos': torch.as_tensor(videos).float().unsqueeze(0)}


class EncoderSemanticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_b8_view_identity_and_other_sample_shuffle_invariance(self):
        # Full acceptance geometry: B=8, V=2, T'=2, S=576, D=1024.
        markers = torch.arange(16).reshape(8, 2, 1, 1, 1).float()
        encoded = markers.expand(8, 2, 2, 576, 1024)
        fused = VJEPAEncoderAdapter.fuse_views(encoded)
        self.assertEqual(tuple(fused.shape), (8, 2, 576, 2048))
        for batch in range(8):
            self.assertTrue((fused[batch, ..., :1024] == batch * 2).all())
            self.assertTrue((fused[batch, ..., 1024:] == batch * 2 + 1).all())
        order = torch.tensor([0, 7, 4, 2, 6, 3, 1, 5])
        shuffled = VJEPAEncoderAdapter.fuse_views(encoded[order])
        torch.testing.assert_close(shuffled[0], fused[0])
        torch.testing.assert_close(shuffled, fused[order])

    def test_target_perturbation_cannot_reach_context_but_changes_teacher_both_versions(self):
        for family in ('vjepa2', 'vjepa21'):
            with self.subTest(family=family):
                encoder = NoncausalEncoder(family)
                adapter = VJEPAEncoderAdapter(encoder, passthrough_processor)
                video = torch.full((2, 2, 4, 3, adapter.image_size, adapter.image_size), 32, dtype=torch.uint8)
                changed = video.clone()
                changed[:, :, 2:] = 224
                ctx = adapter.encode_context(video[:, :, :2])
                ctx_changed = adapter.encode_context(changed[:, :, :2])
                teacher = adapter.encode_teacher(video)
                teacher_changed = adapter.encode_teacher(changed)
                torch.testing.assert_close(ctx, ctx_changed, rtol=0, atol=0)
                self.assertGreater(float((teacher[:, :, 1:] - teacher_changed[:, :, 1:]).abs().max()), 0.)
                self.assertEqual(encoder.calls, [2, 2, 4, 4])
                self.assertFalse(ctx.requires_grad)
                self.assertFalse(teacher.requires_grad)
                self.assertFalse(encoder.training)
                prediction = VJEPAEncoderAdapter.fuse_views(ctx)
                target = VJEPAEncoderAdapter.fuse_views(teacher)[:, 1:]
                changed_target = VJEPAEncoderAdapter.fuse_views(teacher_changed)[:, 1:]
                valid = torch.ones(2, 1, dtype=torch.bool)
                self.assertNotEqual(float(masked_world_model_loss(prediction, target, valid)),
                                    float(masked_world_model_loss(prediction, changed_target, valid)))


class MaskSemanticsTest(unittest.TestCase):
    def test_temporal_normalization_precedes_sample_weight(self):
        values = torch.tensor([[2., 4., 999.], [6., 999., 999.]], requires_grad=True)
        valid = torch.tensor([[True, True, False], [True, False, False]])
        per_sample = masked_temporal_mean(values, valid)
        torch.testing.assert_close(per_sample, torch.tensor([3., 6.]))
        weights = torch.tensor([2., .5])
        weighted = (per_sample * weights).mean()
        torch.testing.assert_close(weighted, torch.tensor(4.5))
        weighted.backward()
        self.assertTrue((values.grad[~valid] == 0).all())

    def test_wm_all_invalid_is_safe_differentiable_zero(self):
        pred = torch.randn(2, 1, 4, 8, requires_grad=True)
        target = torch.randn_like(pred)
        loss = masked_world_model_loss(pred, target, torch.zeros(2, 1, dtype=torch.bool))
        self.assertEqual(float(loss), 0.)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertEqual(float(pred.grad.abs().sum()), 0.)

    def test_masked_invalid_wm_targets_cannot_change_loss(self):
        pred = torch.randn(2, 2, 4, 8, requires_grad=True)
        target = torch.randn_like(pred)
        valid = torch.tensor([[True, False], [False, True]])
        baseline = masked_world_model_loss(pred, target, valid)
        target[~valid] = 1e8
        torch.testing.assert_close(masked_world_model_loss(pred, target, valid), baseline)

    def test_pair_requires_both_frames_and_both_views_of_each_tubelet(self):
        valid = torch.ones(1, 2, 6, dtype=torch.bool)
        torch.testing.assert_close(video_pair_validity(valid, 2), torch.tensor([[True, True]]))
        valid[0, 1, 5] = False
        torch.testing.assert_close(video_pair_validity(valid, 2), torch.tensor([[True, False]]))
        valid[0, 0, 2] = False
        self.assertFalse(video_pair_validity(valid, 2).any())


class ActionIdentityEncoder(nn.Module):
    def forward(self, actions, timesteps):
        return actions


class CrossTimeMixer(nn.Module):
    """Make valid predictions depend on all tokens, as DiT self-attention does."""
    def forward(self, hidden_states, encoder_hidden_states, **kwargs):
        return hidden_states + hidden_states.mean(dim=1, keepdim=True) + encoder_hidden_states.mean(dim=1, keepdim=True)


def minimal_action_head():
    # Exercise the production forward/loss with a deterministic, small temporal mixer.
    head = FlowmatchingActionHead.__new__(FlowmatchingActionHead)
    nn.Module.__init__(head)
    head.config = SimpleNamespace(add_pos_embed=False)
    head.action_dim = 9
    head.num_timestep_buckets = 10
    head.action_encoder = ActionIdentityEncoder()
    head.future_tokens = nn.Embedding(2, 9)
    head.model = CrossTimeMixer()
    head.action_decoder = nn.Linear(9, 9)
    head.rotation_loss_enabled = True
    head.rotation_loss_weight = .1
    head.rotation_start_dim = 3
    head.rotation_dim = 6
    head.register_buffer('_action_norm_low', -torch.ones(9), persistent=False)
    head.register_buffer('_action_norm_high', torch.ones(9), persistent=False)
    head.sample_time = lambda batch_size, device, dtype: torch.full((batch_size,), .5, device=device, dtype=dtype)
    return head


class ActionInputMaskTest(unittest.TestCase):
    def test_invalid_pose_cannot_contaminate_valid_tokens_via_dit(self):
        head = minimal_action_head()
        vl = torch.randn(2, 2, 9, requires_grad=True)
        actions = torch.randn(2, 7, 9)
        valid = torch.tensor([[True] * 5 + [False] * 2, [True] * 4 + [False] * 3])
        torch.manual_seed(29)
        baseline = head(vl, actions, action_loss_valid=valid, reduction='none', return_loss_components=True)
        for perturbation in (1e6, float('nan')):
            changed = actions.clone()
            changed[~valid] = perturbation
            torch.manual_seed(29)
            actual = head(vl, changed, action_loss_valid=valid, reduction='none', return_loss_components=True)
            for name in baseline:
                torch.testing.assert_close(actual[name], baseline[name], rtol=0, atol=0)
        baseline['action_loss'].mean().backward()
        self.assertTrue(torch.isfinite(vl.grad).all())
        self.assertGreater(float(vl.grad.abs().sum()), 0.)

    def test_all_invalid_actions_have_zero_flow_and_rotation_loss(self):
        head = minimal_action_head()
        vl = torch.randn(2, 2, 9, requires_grad=True)
        result = head(vl, torch.full((2, 7, 9), float('nan')),
                      action_loss_valid=torch.zeros(2, 7, dtype=torch.bool),
                      reduction='none', return_loss_components=True)
        for value in result.values():
            torch.testing.assert_close(value, torch.zeros(2))
        result['action_loss'].sum().backward()
        self.assertTrue(torch.isfinite(vl.grad).all())


class QueryPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, context, action_queries):
        return self.scale * context + action_queries.mean(dim=1, keepdim=True)


class WorldModelIntegrationTest(unittest.TestCase):
    def test_invalid_pixels_are_sanitized_before_noncausal_teacher_and_context(self):
        from starVLA.model.framework.VLA_JEPA import VLA_JEPA
        for family in ('vjepa2', 'vjepa21'):
            with self.subTest(family=family):
                model = VLA_JEPA.__new__(VLA_JEPA)
                nn.Module.__init__(model)
                model.vj_encoder = NoncausalEncoder(family)
                model.vj_encoder_adapter = VJEPAEncoderAdapter(model.vj_encoder, passthrough_processor)
                model.vj_predictor = QueryPredictor()
                size = model.vj_encoder_adapter.image_size
                video = torch.full((2, 2, 4, 3, size, size), 32.)
                valid = torch.ones(2, 2, 4, dtype=torch.bool)
                valid[0, 1, 3] = False
                queries = torch.randn(2, 8, 2048, requires_grad=True)
                baseline, latents = model._compute_world_model_loss(video, queries, valid, return_latents=True)
                for value in (1e8, float('nan')):
                    changed = video.clone()
                    changed[0, 1, 3] = value
                    actual, actual_latents = model._compute_world_model_loss(changed, queries, valid, return_latents=True)
                    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
                    # Compare even the invalid sample's target to expose contamination
                    # that an all-invalid pair's zero loss would otherwise hide.
                    for key in ('context', 'target', 'prediction'):
                        torch.testing.assert_close(actual_latents[key], latents[key], rtol=0, atol=0)
                baseline.backward()
                self.assertEqual(float(queries.grad[0].abs().sum()), 0.)
                self.assertGreater(float(queries.grad[1].abs().sum()), 0.)
                self.assertTrue(all(p.grad is None for p in model.vj_encoder.parameters()))
                self.assertIsNotNone(model.vj_predictor.scale.grad)
                self.assertFalse(model.vj_encoder.training)


if __name__ == '__main__':
    unittest.main()
