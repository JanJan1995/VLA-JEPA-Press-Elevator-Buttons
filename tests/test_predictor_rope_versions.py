"""RoPE algebra, legacy compatibility, and checkpoint semantic version guards.

Primary reference: https://github.com/facebookresearch/vjepa2/pull/15
The official maintainers deliberately retain legacy pretrained semantics.
"""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from starVLA.model.modules.world_model.vj2_modules import (
    ACRoPEAttention, RoPEAttention, rotate_queries_or_keys,
)
from starVLA.model.modules.world_model.vj2_predictor import (
    VisionTransformerPredictorAC, predictor_rope_version_from_state_dict,
)
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils


def original_legacy_rotation(x, pos):
    """Frozen original expansion, independent of the new version selection."""
    d = x.shape[-1]
    omega = torch.arange(d // 2, dtype=x.dtype, device=x.device)
    omega /= d / 2.0
    omega = 1.0 / 10000 ** omega
    freq = torch.einsum("..., f -> ... f", pos, omega)
    sin = freq.sin().squeeze(-1).repeat(1, 1, 1, 2)
    cos = freq.cos().squeeze(-1).repeat(1, 1, 1, 2)
    y1, y2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    return x * cos + torch.stack((-y2, y1), -1).flatten(-2) * sin


def pairwise_reference(x, pos):
    """Explicit independent 2x2 rotations, without frequency expansion."""
    d = x.shape[-1]
    out = torch.empty_like(x)
    for pair in range(d // 2):
        angle = pos / (10000 ** (pair / (d / 2)))
        a, b = x[..., 2 * pair], x[..., 2 * pair + 1]
        out[..., 2 * pair] = a * angle.cos() - b * angle.sin()
        out[..., 2 * pair + 1] = a * angle.sin() + b * angle.cos()
    return out


def predictor(version="legacy", **kwargs):
    return VisionTransformerPredictorAC(
        img_size=32, patch_size=16, num_frames=2, tubelet_size=1,
        embed_dim=24, action_embed_dim=16, predictor_embed_dim=48,
        depth=1, num_heads=2, num_add_tokens=2, rope_version=version, **kwargs,
    )


class RoPEAlgebraTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_default_and_explicit_legacy_are_bitwise_original(self):
        for dtype in (torch.float32, torch.bfloat16):
            for batched_positions in (False, True):
                with self.subTest(dtype=dtype, batched=batched_positions):
                    x = torch.randn(2, 3, 5, 8, dtype=dtype)
                    pos = torch.arange(5, dtype=torch.float32)
                    if batched_positions:
                        pos = pos.expand(2, 3, 5)
                    expected = original_legacy_rotation(x, pos)
                    self.assertTrue(torch.equal(rotate_queries_or_keys(x, pos), expected))
                    self.assertTrue(torch.equal(rotate_queries_or_keys(x, pos, "legacy"), expected))

    def test_corrected_matches_independent_rotation_and_preserves_norm(self):
        for dim in (2, 8, 42):
            for batched_positions in (False, True):
                with self.subTest(dim=dim, batched=batched_positions):
                    x = torch.randn(2, 3, 5, dim, dtype=torch.float64)
                    pos = torch.tensor([0., 1., 6., 18., 37.], dtype=torch.float64)
                    if batched_positions:
                        pos = pos.expand(2, 3, 5)
                    got = rotate_queries_or_keys(x, pos, "corrected")
                    torch.testing.assert_close(got, pairwise_reference(x, pos), atol=1e-12, rtol=1e-12)
                    torch.testing.assert_close(got.norm(dim=-1), x.norm(dim=-1), atol=1e-12, rtol=1e-12)

    def test_corrected_preserves_relative_position_dot_product(self):
        x, y = (torch.randn(2, 3, 5, 8, dtype=torch.float64) for _ in range(2))
        p = torch.arange(5, dtype=torch.float64)
        q = p * 3 + 0.5
        left = (rotate_queries_or_keys(x, p, "corrected") * rotate_queries_or_keys(y, q, "corrected")).sum(-1)
        right = (x * rotate_queries_or_keys(y, q - p, "corrected")).sum(-1)
        torch.testing.assert_close(left, right, atol=1e-12, rtol=1e-12)

    def test_unknown_version_fails_before_forward(self):
        for constructor in (lambda: predictor("typo"),
                            lambda: ACRoPEAttention(48, num_heads=2, rope_version="typo"),
                            lambda: rotate_queries_or_keys(torch.ones(1, 1, 2, 8), torch.arange(2), "typo")):
            with self.assertRaisesRegex(ValueError, "rope_version"):
                constructor()


class PredictorRoPEVersionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_corrected_propagates_to_action_and_spatial_rotations_with_gradient(self):
        model = predictor("corrected")
        x = torch.randn(2, 8, 24, requires_grad=True)  # two frames, 2x2 patches
        actions = torch.randn(2, 4, 16, requires_grad=True)
        with patch("starVLA.model.modules.world_model.vj2_modules.rotate_queries_or_keys", wraps=rotate_queries_or_keys) as rotate:
            output = model(x, actions)
        self.assertEqual(output.shape, x.shape)
        self.assertEqual(rotate.call_count, 10)  # two action types x Q/K, plus temporal/height/width Q/K
        self.assertTrue(all(call.kwargs["rope_version"] == "corrected" for call in rotate.call_args_list))
        output.square().mean().backward()
        for gradient in (x.grad, actions.grad, model.predictor_embed.weight.grad):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0.)

    def test_generic_rope_attention_also_uses_explicit_version(self):
        model = RoPEAttention(48, num_heads=2, grid_size=2, rope_version="corrected")
        with patch("starVLA.model.modules.world_model.vj2_modules.rotate_queries_or_keys", wraps=rotate_queries_or_keys) as rotate:
            out = model(torch.randn(2, 4, 48))
        self.assertEqual(out.shape, (2, 4, 48))
        self.assertEqual(rotate.call_count, 6)
        self.assertTrue(all(call.kwargs["rope_version"] == "corrected" for call in rotate.call_args_list))

    def test_corrected_bfloat16_autocast_forward_backward(self):
        model = predictor("corrected")
        x = torch.randn(1, 4, 24, requires_grad=True)
        actions = torch.randn(1, 2, 16, requires_grad=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = model(x, actions)
        output.float().square().mean().backward()
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(actions.grad).all())

    def test_legacy_key_set_stays_unversioned_corrected_marker_is_integer(self):
        legacy, corrected = predictor(), predictor("corrected")
        self.assertNotIn("_rope_version_id", legacy.state_dict())
        self.assertEqual(set(corrected.state_dict()) - set(legacy.state_dict()), {"_rope_version_id"})
        corrected.bfloat16()
        self.assertEqual(corrected._rope_version_id.dtype, torch.uint8)
        self.assertEqual(predictor_rope_version_from_state_dict(legacy.state_dict()), "legacy")
        self.assertEqual(predictor_rope_version_from_state_dict(corrected.state_dict()), "corrected")

    def test_matching_versions_strict_load_and_identical_outputs(self):
        x, actions = torch.randn(1, 4, 24), torch.randn(1, 2, 16)
        for version in ("legacy", "corrected"):
            source, target = predictor(version), predictor(version)
            result = target.load_state_dict(source.state_dict(), strict=True)
            self.assertEqual(result.missing_keys, [])
            self.assertEqual(result.unexpected_keys, [])
            torch.testing.assert_close(source(x, actions), target(x, actions), atol=0, rtol=0)

    def test_cross_version_load_rejected_even_nonstrict_before_predictor_mutation(self):
        for source_version, target_version in (("legacy", "corrected"), ("corrected", "legacy")):
            for strict in (True, False):
                source, target = predictor(source_version), predictor(target_version)
                before = {key: value.clone() for key, value in target.state_dict().items()}
                with self.assertRaisesRegex(RuntimeError, "RoPE version mismatch"):
                    target.load_state_dict(source.state_dict(), strict=strict)
                self.assertTrue(all(torch.equal(value, target.state_dict()[key]) for key, value in before.items()))

    def test_nested_parent_load_and_identification_use_predictor_prefix(self):
        source, target = nn.Module(), nn.Module()
        source.vj_predictor = predictor("corrected")
        target.vj_predictor = predictor("corrected")
        self.assertEqual(predictor_rope_version_from_state_dict(source.state_dict(), "vj_predictor."), "corrected")
        target.load_state_dict(source.state_dict(), strict=True)
        target.vj_predictor = predictor("legacy")
        with self.assertRaisesRegex(RuntimeError, "RoPE version mismatch"):
            target.load_state_dict(source.state_dict(), strict=False)

    def test_malformed_or_unknown_marker_is_rejected(self):
        for marker in (1, torch.tensor(1.), torch.tensor([1], dtype=torch.uint8), torch.tensor(2, dtype=torch.uint8)):
            with self.assertRaisesRegex(ValueError, "marker"):
                predictor_rope_version_from_state_dict({"_rope_version_id": marker})


class PredictorWarmstartGuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def model(self, version, stem_value):
        model = nn.Module()
        # Register another branch first to expose partial mutation on full load.
        model.stem = nn.Linear(3, 3)
        with torch.no_grad():
            model.stem.weight.fill_(stem_value)
            model.stem.bias.fill_(stem_value)
        model.vj_predictor = predictor(version)
        return model

    def assert_rejected_before_any_copy(self, paths):
        for source_version, target_version in (("legacy", "corrected"), ("corrected", "legacy")):
            source, target = self.model(source_version, 7.), self.model(target_version, -3.)
            before = {key: value.clone() for key, value in target.state_dict().items()}
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "source.pt"
                torch.save(source.state_dict(), path)
                with self.assertRaisesRegex(ValueError, "RoPE mismatch"):
                    TrainerUtils.load_pretrained_backbones(target, str(path), paths)
            self.assertTrue(all(torch.equal(value, target.state_dict()[key]) for key, value in before.items()))

    def test_nested_predictor_blocks_cannot_bypass_parent_version_guard(self):
        self.assert_rejected_before_any_copy("vj_predictor.predictor_blocks")

    def test_multi_module_and_full_load_reject_before_mutating_earlier_branch(self):
        for paths in ("stem,vj_predictor.predictor_blocks", None):
            with self.subTest(paths=paths):
                self.assert_rejected_before_any_copy(paths)

    def test_unrelated_warmstart_leaves_fresh_corrected_predictor_untouched(self):
        source, target = self.model("legacy", 7.), self.model("corrected", -3.)
        before = {key: value.clone() for key, value in target.vj_predictor.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.pt"
            torch.save(source.state_dict(), path)
            TrainerUtils.load_pretrained_backbones(target, str(path), "stem")
        torch.testing.assert_close(target.stem.weight, source.stem.weight)
        self.assertTrue(all(torch.equal(value, target.vj_predictor.state_dict()[key]) for key, value in before.items()))


if __name__ == "__main__":
    unittest.main()
