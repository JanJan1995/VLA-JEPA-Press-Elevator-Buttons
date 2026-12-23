"""H2 source-time, bounded final hold, and current-anchor SARM contracts."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from starVLA.dataloader.lerobot_v3_datasets import (
    VLAJEPALeRobotDataset, SARMStageLabels, _build_delta_timestamps,
    final_pose_hold_validity, resolve_video_offsets, _validate_hold_action_semantics,
)
from starVLA.model.modules.world_model.loss_utils import video_pair_validity


HOLD = {'enabled': True, 'max_extension_frames': 14, 'value_policy': 'repeat_last',
        'supervise_action': True, 'supervise_video': True, 'keep_all_real_anchors': True,
        'tubelet_validity': 'all_frames_within_extension', 'preserve_raw_masks': True,
        'require_success': True, 'required_sarm_stage': 2}
ACTION_OFFSETS = np.array([1, 4, 7, 10, 13, 16, 19])
VIDEO_OFFSETS = np.array([0, 6, 12, 18])


class SyntheticEpisode:
    def __len__(self):
        return 60

    def __getitem__(self, index):
        end = 59
        poses = torch.tensor(np.minimum(index + np.r_[0, ACTION_OFFSETS], end), dtype=torch.float32)[:, None].repeat(1, 9)
        frames = torch.tensor(np.minimum(index + VIDEO_OFFSETS, end), dtype=torch.float32)[:, None, None, None].expand(4, 3, 8, 12) / 60
        raw_video = torch.from_numpy(index + VIDEO_OFFSETS > end)
        return {'up': frames, 'wrist': frames,
                'up_is_pad': raw_video, 'wrist_is_pad': raw_video,
                'pose': poses, 'pose_is_pad': torch.from_numpy(index + np.r_[0, ACTION_OFFSETS] > end),
                'task': 'Press button.', 'episode_index': torch.tensor(0),
                'frame_index': torch.tensor(index), 'index': torch.tensor(index)}


class FinalHoldDatasetTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def make_dataset(self, success=True, final_stage=2, keep_ranges=None, stage_rows=60, required_future_steps=19):
        episode = {'episode_index': 0, 'dataset_from_index': 0, 'dataset_to_index': 60}
        if success is not None:
            episode['success'] = success
        metadata = SimpleNamespace(episodes=[episode], total_episodes=1, total_frames=60, fps=30,
                                   features={'pose': {'shape': [9]}},
                                   stats={'pose': {'min': [0.] * 9, 'max': [60.] * 9}})
        stages = np.where(np.arange(60) < 20, 0, np.where(np.arange(60) < 40, 1, 2))
        stages[-1] = final_stage
        path = Path(self.temp.name) / 'stages.parquet'
        pd.DataFrame({'index': np.arange(60), 'episode_index': [0] * 60,
                      'frame_index': np.arange(60), 'stage_dense': stages}).iloc[:stage_rows].to_parquet(path)
        return VLAJEPALeRobotDataset(
            SyntheticEpisode(), metadata, ['up', 'wrist'], 'pose', 'pose',
            image_size=8, video_size=16, normalized_arm_dims=0,
            required_future_steps=required_future_steps, require_full_horizon=False,
            action_horizon=7, action_start_offset=1, action_stride=3,
            video_offsets=VIDEO_OFFSETS.tolist(), final_pose_hold=HOLD,
            stage_labels=SARMStageLabels(path), policy_keep_ranges=keep_ranges,
        )

    def test_at_episode_end_five_actions_valid_two_invalid_and_raw_masks_preserved(self):
        dataset = self.make_dataset()
        sample = dataset[59]
        self.assertEqual(sample['action_loss_valid'].tolist(), [True] * 5 + [False] * 2)
        self.assertEqual(sample['action_is_pad'].tolist(), [True] * 7)
        self.assertEqual(sample['video_is_pad'].tolist(), [[False, True, True, True]] * 2)
        self.assertEqual(sample['video_frame_valid'].tolist(), [[True, True, True, False]] * 2)
        self.assertTrue(np.all(sample['action'] == 59))
        self.assertEqual(dataset.indices.tolist(), list(range(60)))

    def test_h2_wm_pair_boundary_e_minus_4_valid_e_minus_3_invalid(self):
        dataset = self.make_dataset()
        for anchor, expected in ((55, True), (56, False)):
            sample = dataset[anchor]
            frame_valid = torch.from_numpy(sample['video_frame_valid']).unsqueeze(0)
            self.assertEqual(bool(video_pair_validity(frame_valid, 2)[0, 0]), expected)

    def test_hold_requires_success_and_terminal_stage2(self):
        for success, stage in ((False, 2), (None, 2), (True, 1)):
            with self.subTest(success=success, terminal_stage=stage):
                dataset = self.make_dataset(success, stage)
                self.assertFalse(dataset.hold_eligible[0])
                sample = dataset[59]
                self.assertFalse(sample['action_loss_valid'].any())
                self.assertEqual(sample['video_frame_valid'].tolist(), [[True, False, False, False]] * 2)

    def test_truncated_stage_sidecar_cannot_authorize_terminal_hold(self):
        dataset = self.make_dataset(stage_rows=59)
        self.assertFalse(dataset.hold_eligible[0])

    def test_current_anchor_stage_not_future_stage(self):
        dataset = self.make_dataset()
        sample = dataset[19]
        self.assertEqual(sample['stage_dense'], 0)
        self.assertEqual(dataset[20]['stage_dense'], 1)
        self.assertEqual(dataset[40]['stage_dense'], 2)
        # Every action at anchor 19 occurs after stage transition; label remains current stage 0.
        self.assertTrue(np.all(sample['action'][:, 0] >= 20))

    def test_internal_keep_gap_cannot_be_extended_with_final_hold(self):
        dataset = self.make_dataset(keep_ranges={0: [(0, 20), (30, 60)]})
        self.assertEqual(dataset.indices.tolist(), [0] + list(range(30, 60)))
        self.assertTrue(all(anchor not in dataset.indices for anchor in range(1, 30)))

    def test_underreported_future_span_still_cannot_cross_internal_gap(self):
        dataset = self.make_dataset(keep_ranges={0: [(0, 20), (30, 60)]}, required_future_steps=0)
        self.assertEqual(dataset.indices.tolist(), [0] + list(range(30, 60)))

    def test_stage_sidecar_identity_mismatch_is_rejected(self):
        labels = self.make_dataset().stage_labels
        with self.assertRaisesRegex(ValueError, 'identity'):
            labels.lookup(19, 0, 20)


class HorizonContractTest(unittest.TestCase):
    def test_hold_overflow_14_valid_15_invalid_and_internal_raw_pad_remains_invalid(self):
        result = final_pose_hold_validity(59, 59, [14, 15], [True, True], HOLD, True, True)
        self.assertEqual(result.tolist(), [True, False])
        result = final_pose_hold_validity(10, 59, [0, 6], [False, True], HOLD, True, True)
        self.assertEqual(result.tolist(), [True, False])

    def test_h2_source_frame_offsets_and_actual_fps_are_used(self):
        offsets = resolve_video_offsets({'video_sampling_profile': 'h2_uniform_sparse'}, 4)
        self.assertEqual(offsets, [0, 6, 12, 18])
        for fps in (15, 30, 60):
            timestamps = _build_delta_timestamps(fps, ['up', 'wrist'], 'pose', 'pose', 4, 7,
                                                 action_start_offset=1, action_stride=3, video_offsets=offsets)
            self.assertEqual(timestamps['up'], [offset / fps for offset in offsets])
            self.assertEqual(timestamps['pose'], [offset / fps for offset in [0, 1, 4, 7, 10, 13, 16, 19]])
            self.assertAlmostEqual(timestamps['up'][-1] - timestamps['up'][0], 18 / fps)
            self.assertAlmostEqual(timestamps['pose'][-1] - timestamps['pose'][1], 18 / fps)

    def test_hold_rejects_delta_velocity_and_unknown_action_semantics(self):
        supported = {'final_pose_hold': HOLD, 'action_type': 'absolute_j6_rot6d',
                     'action_key': 'observation.ee_state'}
        _validate_hold_action_semantics(supported)
        for action_type in ('delta_pose', 'velocity', 'torque', 'unknown'):
            with self.subTest(action_type=action_type), self.assertRaises(ValueError):
                _validate_hold_action_semantics(dict(supported, action_type=action_type))
        with self.assertRaises(ValueError):
            _validate_hold_action_semantics(dict(supported, action_key='action'))

    def test_invalid_profiles_and_offsets_rejected(self):
        with self.assertRaises(ValueError):
            resolve_video_offsets({'video_sampling_profile': 'unknown'}, 4)
        for offsets in ([0, 6, 12], [-1, 6, 12, 18], [0, 6, 6, 18], [0, 6, 18, 12], [0, 6, 12, 19], [0, True, 12, 18]):
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                resolve_video_offsets({'video_sampling_profile': 'h2_uniform_sparse',
                                       'video_sampling_profiles': {'h2_uniform_sparse': offsets}}, 4)


if __name__ == '__main__':
    unittest.main()
