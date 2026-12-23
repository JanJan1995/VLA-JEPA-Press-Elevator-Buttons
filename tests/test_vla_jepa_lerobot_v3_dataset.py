import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from starVLA.dataloader.lerobot_v3_datasets import (
    VLAJEPALeRobotDataset,
    RABCProgressWeights,
    _build_delta_timestamps,
    _normalize_min_max,
    _resolve_padding_policy,
    _stratified_episode_split,
)


class _FakeMetadata:
    fps = 30
    root = "/tmp/fake_piper_dataset"
    total_episodes = 1
    total_frames = 10
    episodes = [{"episode_index": 3, "dataset_from_index": 0, "dataset_to_index": 10}]
    features = {
        "action": {"shape": [7]},
        "observation.state": {"shape": [7]},
    }
    stats = {
        "action": {"min": [0.0] * 7, "max": [10.0] * 7},
        "observation.state": {"min": [0.0] * 7, "max": [10.0] * 7},
    }


class _FakeDataset:
    def __len__(self):
        return 1

    def __getitem__(self, index):
        del index
        video = torch.linspace(0, 1, 4 * 3 * 8 * 12).reshape(4, 3, 8, 12)
        return {
            "observation.images.up": video,
            "observation.images.wrist": video.flip(-1),
            "observation.images.up_is_pad": torch.tensor([False, False, False, True]),
            "observation.images.wrist_is_pad": torch.tensor([False, False, False, True]),
            "observation.state": torch.tensor([[5.0] * 6 + [0.01]]),
            "action": torch.tensor([[5.0] * 6 + [0.02]] * 7),
            "action_is_pad": torch.tensor([False] * 5 + [True] * 2),
            "task": "Press the target elevator button.",
            "episode_index": torch.tensor(3),
            "frame_index": torch.tensor(9),
        }


class _FakeEEPoseMetadata:
    fps = 30
    root = "/tmp/fake_piper_ee_pose_dataset"
    total_episodes = 1
    total_frames = 10
    episodes = [{"dataset_from_index": 0, "dataset_to_index": 10}]
    features = {
        "ee_action": {"shape": [9]},
        "observation.ee_state": {"shape": [9]},
    }
    stats = {
        "ee_action": {"min": [-1.0] * 9, "max": [1.0] * 9},
        "observation.ee_state": {"min": [-1.0] * 9, "max": [1.0] * 9},
    }


class _FakeEEPoseDataset:
    def __len__(self):
        return 1

    def __getitem__(self, index):
        del index
        video = torch.linspace(0, 1, 4 * 3 * 8 * 12).reshape(4, 3, 8, 12)
        return {
            "observation.images.up": video,
            "observation.images.wrist": video.flip(-1),
            "observation.images.up_is_pad": torch.tensor([False] * 4),
            "observation.images.wrist_is_pad": torch.tensor([False] * 4),
            "observation.ee_state": torch.zeros(1, 9),
            "ee_action": torch.zeros(7, 9),
            "action_is_pad": torch.tensor([False] * 7),
            "task": "Press the target elevator button.",
            "episode_index": torch.tensor(0),
            "frame_index": torch.tensor(0),
        }


class _FakeSharedObservationDataset:
    def __len__(self):
        return 10

    def __getitem__(self, index):
        video = torch.zeros(4, 3, 8, 12)
        # Requested sparse offsets for start=1, horizon=7, stride=3:
        # current state 0, then targets 1, 4, 7, ..., 19.
        sequence = torch.tensor([0, 1, 4, 7, 10, 13, 16, 19], dtype=torch.float32)
        sequence = sequence[:, None].repeat(1, 9)
        return {
            "observation.images.up": video,
            "observation.images.wrist": video,
            "observation.images.up_is_pad": torch.tensor([False] * 4),
            "observation.images.wrist_is_pad": torch.tensor([False] * 4),
            "observation.ee_state": sequence,
            "observation.ee_state_is_pad": torch.tensor([False] * 6 + [True] * 2),
            "task": "Press the target elevator button.",
            "episode_index": torch.tensor(0),
            "frame_index": torch.tensor(index),
            "index": torch.tensor(index),
        }


class TestVLAJEPALeRobotV3Dataset(unittest.TestCase):
    def test_episode_split_is_deterministic_disjoint_and_task_balanced(self):
        class Metadata:
            episodes = [
                {
                    "episode_index": episode_index,
                    "tasks": [f"task-{episode_index // 10}"],
                }
                for episode_index in range(120)
            ]

        train_ids, eval_ids, manifest = _stratified_episode_split(Metadata(), eval_ratio=0.1, seed=42)
        train_ids_again, eval_ids_again, _ = _stratified_episode_split(Metadata(), eval_ratio=0.1, seed=42)

        self.assertEqual(train_ids, train_ids_again)
        self.assertEqual(eval_ids, eval_ids_again)
        self.assertEqual(len(train_ids), 108)
        self.assertEqual(len(eval_ids), 12)
        self.assertFalse(set(train_ids) & set(eval_ids))
        self.assertEqual(set(train_ids) | set(eval_ids), set(range(120)))
        self.assertTrue(all(counts["eval"] == 1 for counts in manifest["task_counts"].values()))

    def test_temporal_indices_keep_state_at_current_frame(self):
        timestamps = _build_delta_timestamps(
            fps=30,
            image_keys=["up", "wrist"],
            state_key="state",
            action_key="action",
            video_horizon=4,
            action_horizon=7,
        )
        self.assertEqual(timestamps["up"], [0.0, 1 / 30, 2 / 30, 3 / 30])
        self.assertEqual(timestamps["wrist"], timestamps["up"])
        self.assertEqual(timestamps["state"], [0.0])
        self.assertEqual(len(timestamps["action"]), 7)

    def test_shared_observation_source_is_requested_once_with_future_offsets(self):
        timestamps = _build_delta_timestamps(
            fps=30,
            image_keys=["up", "wrist"],
            state_key="observation.ee_state",
            action_key="observation.ee_state",
            video_horizon=4,
            action_horizon=7,
            action_start_offset=1,
        )
        self.assertEqual(
            timestamps["observation.ee_state"],
            [step / 30 for step in [0, 1, 4, 7, 10, 13, 16, 19]],
        )

    def test_action_stride_can_be_overridden(self):
        timestamps = _build_delta_timestamps(
            fps=30,
            image_keys=["up", "wrist"],
            state_key="observation.ee_state",
            action_key="observation.ee_state",
            video_horizon=4,
            action_horizon=4,
            action_start_offset=1,
            action_stride=2,
        )
        self.assertEqual(timestamps["observation.ee_state"], [0.0, 1 / 30, 3 / 30, 5 / 30, 7 / 30])

    def test_first_last_padding_marks_repeated_future_targets_as_valid(self):
        require_full_horizon, treat_padding_as_valid = _resolve_padding_policy(
            {
                "padding_strategy": "first_last",
                "require_full_horizon": False,
                "treat_action_padding_as_valid": True,
            }
        )
        self.assertFalse(require_full_horizon)
        self.assertTrue(treat_padding_as_valid)

    def test_normalization_leaves_gripper_unchanged(self):
        values = torch.tensor([[5.0] * 6 + [0.02]])
        normalized = _normalize_min_max(values, _FakeMetadata.stats["action"], normalized_dims=6)
        torch.testing.assert_close(normalized[0, :6], torch.zeros(6))
        self.assertAlmostEqual(normalized[0, 6].item(), 0.02)

    def test_adapter_preserves_two_camera_video_and_padding(self):
        dataset = VLAJEPALeRobotDataset(
            dataset=_FakeDataset(),
            metadata=_FakeMetadata(),
            image_keys=["observation.images.up", "observation.images.wrist"],
            state_key="observation.state",
            action_key="action",
            image_size=16,
            video_size=20,
            normalized_arm_dims=6,
            required_future_steps=6,
            require_full_horizon=False,
        )
        sample = dataset[0]

        self.assertEqual(sample["video"].shape, (2, 4, 20, 20, 3))
        self.assertEqual(sample["video"].dtype, np.uint8)
        self.assertEqual(len(sample["image"]), 2)
        self.assertEqual(sample["image"][0].size, (16, 16))
        self.assertEqual(sample["state"].shape, (1, 7))
        self.assertEqual(sample["action"].shape, (7, 7))
        self.assertEqual(sample["video_is_pad"].tolist(), [[False, False, False, True]] * 2)
        self.assertEqual(sample["action_is_pad"].tolist(), [False] * 5 + [True] * 2)
        self.assertAlmostEqual(float(sample["state"][0, 6]), 0.01, places=6)
        self.assertAlmostEqual(float(sample["action"][0, 6]), 0.02, places=6)

    def test_adapter_supports_nine_dimensional_ee_pose(self):
        dataset = VLAJEPALeRobotDataset(
            dataset=_FakeEEPoseDataset(),
            metadata=_FakeEEPoseMetadata(),
            image_keys=["observation.images.up", "observation.images.wrist"],
            state_key="observation.ee_state",
            action_key="ee_action",
            image_size=16,
            video_size=20,
            normalized_arm_dims=9,
            required_future_steps=6,
            require_full_horizon=False,
            expected_action_dim=9,
            expected_state_dim=9,
            normalized_action_dims=9,
            normalized_state_dims=9,
            position_dims=3,
            position_scale=100.0,
        )
        sample = dataset[0]

        self.assertEqual(sample["state"].shape, (1, 9))
        self.assertEqual(sample["action"].shape, (7, 9))
        self.assertEqual(dataset.dataset_statistics["new_embodiment"]["action"]["mask"], [True] * 9)
        self.assertEqual(dataset.dataset_statistics["new_embodiment"]["state"]["mask"], [True] * 9)
        self.assertEqual(dataset.dataset_statistics["new_embodiment"]["action"]["min"][:3], [-100.0] * 3)
        self.assertEqual(dataset.dataset_statistics["new_embodiment"]["state"]["max"][:3], [100.0] * 3)

    def test_shared_observation_source_splits_current_state_and_future_targets(self):
        dataset = VLAJEPALeRobotDataset(
            dataset=_FakeSharedObservationDataset(),
            metadata=_FakeEEPoseMetadata(),
            image_keys=["observation.images.up", "observation.images.wrist"],
            state_key="observation.ee_state",
            action_key="observation.ee_state",
            image_size=16,
            video_size=20,
            normalized_arm_dims=9,
            required_future_steps=7,
            require_full_horizon=False,
            expected_action_dim=9,
            expected_state_dim=9,
            action_horizon=7,
            action_start_offset=1,
            treat_action_padding_as_valid=True,
        )
        sample = dataset[0]

        self.assertEqual(sample["state"].shape, (1, 9))
        self.assertEqual(sample["action"].shape, (7, 9))
        torch.testing.assert_close(torch.from_numpy(sample["state"]), torch.zeros(1, 9))
        self.assertTrue(np.allclose(sample["action"][:, 0], [1, 4, 7, 10, 13, 16, 19]))
        self.assertEqual(sample["action_is_pad"].tolist(), [False] * 5 + [True] * 2)
        self.assertEqual(sample["index"], 0)

    def test_first_last_indices_still_respect_episode_split(self):
        class Metadata(_FakeEEPoseMetadata):
            episodes = [
                {"episode_index": 0, "dataset_from_index": 0, "dataset_to_index": 5},
                {"episode_index": 1, "dataset_from_index": 5, "dataset_to_index": 10},
            ]

        dataset = VLAJEPALeRobotDataset(
            dataset=_FakeSharedObservationDataset(),
            metadata=Metadata(),
            image_keys=["observation.images.up", "observation.images.wrist"],
            state_key="observation.ee_state",
            action_key="observation.ee_state",
            image_size=16,
            video_size=20,
            normalized_arm_dims=9,
            required_future_steps=7,
            require_full_horizon=False,
            action_horizon=7,
            action_start_offset=1,
            included_episode_ids={1},
        )
        self.assertEqual(dataset.indices.tolist(), [5, 6, 7, 8, 9])

    def test_policy_keep_ranges_remove_anchors_and_block_invalid_future_crossing(self):
        class Metadata(_FakeEEPoseMetadata):
            total_episodes = 2
            total_frames = 20
            episodes = [
                {"episode_index": 0, "dataset_from_index": 0, "dataset_to_index": 10},
                {"episode_index": 1, "dataset_from_index": 10, "dataset_to_index": 20},
            ]

        dataset = VLAJEPALeRobotDataset(
            dataset=_FakeSharedObservationDataset(),
            metadata=Metadata(),
            image_keys=["observation.images.up", "observation.images.wrist"],
            state_key="observation.ee_state",
            action_key="observation.ee_state",
            image_size=16,
            video_size=20,
            normalized_arm_dims=9,
            required_future_steps=2,
            require_full_horizon=False,
            action_horizon=1,
            action_start_offset=1,
            policy_keep_ranges={
                0: [(3, 10)],
                1: [(2, 5), (7, 10)],
            },
        )
        # Episode 0 and the last range of episode 1 may use first_last tail
        # padding.  The first range of episode 1 ends at an invalid interval,
        # so only anchor 2 can keep its +2 future target inside that range.
        self.assertEqual(dataset.indices.tolist(), [3, 4, 5, 6, 7, 8, 9, 12, 17, 18, 19])

    def test_rabc_weights_use_episode_bounded_progress_delta(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "progress.parquet"
            pd.DataFrame(
                {
                    "index": np.arange(8),
                    "episode_index": [0] * 4 + [1] * 4,
                    "frame_index": [0, 1, 2, 3] * 2,
                    "progress_dense": [0.0, 0.1, 0.2, 0.2, 0.0, 0.1, 0.2, 0.2],
                }
            ).to_parquet(path)
            weights = RABCProgressWeights(
                path,
                head_mode="dense",
                chunk_size=1,
                kappa=0.05,
                statistics_episode_ids={0},
            )

            first_weight, first_delta = weights.lookup(0, 0, 0)
            terminal_weight, terminal_delta = weights.lookup(3, 0, 3)
            self.assertEqual(first_weight, 1.0)
            self.assertAlmostEqual(first_delta, 0.1, places=6)
            self.assertGreater(terminal_weight, 0.0)
            self.assertAlmostEqual(terminal_delta, 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
