import unittest

import torch

from starVLA.model.modules.action_model.GR00T_ActionHeader import (
    rotation_6d_rows_to_matrix,
    so3_geodesic_auxiliary_loss,
)


class SO3ActionLossTest(unittest.TestCase):
    def test_rot6d_rows_project_to_expected_rotation_matrix(self):
        rotation_6d = torch.tensor([0.0, -1.0, 0.0, 1.0, 0.0, 0.0])
        matrix = rotation_6d_rows_to_matrix(rotation_6d)
        expected = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        torch.testing.assert_close(matrix, expected)

    def test_geodesic_auxiliary_loss_has_physical_angle(self):
        identity = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).reshape(1, 1, 6)
        z_90 = torch.tensor([0.0, -1.0, 0.0, 1.0, 0.0, 0.0]).reshape(1, 1, 6)

        same_loss, same_angle = so3_geodesic_auxiliary_loss(identity, identity)
        quarter_turn_loss, quarter_turn_angle = so3_geodesic_auxiliary_loss(z_90, identity)

        torch.testing.assert_close(same_loss, torch.zeros(1), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(same_angle, torch.zeros(1), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(quarter_turn_loss, torch.ones(1), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(quarter_turn_angle, torch.full((1,), 90.0), atol=1e-5, rtol=0.0)

    def test_geodesic_auxiliary_loss_backpropagates_to_rot6d(self):
        predicted = torch.tensor(
            [[[0.1, -0.9, 0.1, 0.9, 0.1, 0.0]]],
            dtype=torch.float32,
            requires_grad=True,
        )
        target = torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]],
            dtype=torch.float32,
        )
        loss, _ = so3_geodesic_auxiliary_loss(predicted, target)
        loss.mean().backward()

        self.assertIsNotNone(predicted.grad)
        self.assertTrue(torch.isfinite(predicted.grad).all())
        self.assertGreater(float(predicted.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
