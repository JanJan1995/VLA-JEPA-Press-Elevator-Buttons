"""Subtask reporting and immutable encoder/resume identity contracts."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf

from starVLA.training.trainer_utils.subtask_metrics import compute_subtask_metrics
from starVLA.training.trainer_utils.provenance import (
    sha256_file, verify_encoder_provenance, assert_resume_identity,
)


def record(frame, label, prediction=None, episode=0):
    probability = [0., 0., 0.]
    probability[label if prediction is None else prediction] = 1.
    return {'episode_index': episode, 'frame_index': frame, 'label': label, 'probabilities': probability}


class SubtaskMetricsTest(unittest.TestCase):
    def test_perfect_predictions_have_perfect_f1_calibration_and_boundaries(self):
        records = [record(frame, label) for frame, label in enumerate([0, 0, 1, 1, 2, 2])]
        metrics = compute_subtask_metrics(records)
        self.assertEqual(metrics['samples'], 6)
        self.assertEqual(metrics['accuracy'], 1.)
        self.assertEqual(metrics['macro_f1'], 1.)
        self.assertEqual(metrics['ece'], 0.)
        self.assertEqual(metrics['boundary_matches'], 2)
        self.assertEqual(metrics['boundary_mae_frames'], 0.)
        self.assertEqual(metrics['temporal_flicker_rate'], 0.)

    def test_confident_wrong_predictions_have_zero_f1_and_max_ece(self):
        records = [record(i, i, (i + 1) % 3) for i in range(3)]
        metrics = compute_subtask_metrics(records)
        self.assertEqual(metrics['accuracy'], 0.)
        self.assertEqual(metrics['macro_f1'], 0.)
        self.assertEqual(metrics['ece'], 1.)

    def test_ddp_duplicates_and_unsorted_records_do_not_change_metrics(self):
        records = [record(frame, label) for frame, label in enumerate([0, 0, 1, 1, 2, 2])]
        shuffled = [records[i] for i in (4, 1, 5, 0, 2, 3, 2, 0)]
        self.assertEqual(compute_subtask_metrics(shuffled), compute_subtask_metrics(records))

    def test_gaps_and_episode_boundaries_do_not_create_transitions(self):
        records = [record(0, 0), record(2, 1), record(3, 2, episode=1)]
        metrics = compute_subtask_metrics(records)
        self.assertEqual(metrics['adjacent_pairs'], 0)
        self.assertEqual(metrics['boundary_count'], 0)
        self.assertEqual(metrics['boundary_matches'], 0)
        self.assertIsNone(metrics['boundary_mae_frames'])
        self.assertIsNone(metrics['temporal_flicker_rate'])

    def test_delayed_boundary_and_stable_stage_flicker_are_measured(self):
        labels = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        predictions = [0, 0, 0, 0, 1, 1, 2, 2, 2]
        metrics = compute_subtask_metrics([record(i, label, predictions[i]) for i, label in enumerate(labels)])
        self.assertEqual(metrics['boundary_matches'], 2)
        self.assertEqual(metrics['boundary_mae_frames'], .5)
        self.assertAlmostEqual(metrics['temporal_flicker_rate'], 1 / 6)

    def test_invalid_probabilities_are_rejected(self):
        for probabilities in ([1., 0.], [float('nan'), 0., 1.]):
            row = record(0, 0)
            row['probabilities'] = probabilities
            with self.assertRaises(ValueError):
                compute_subtask_metrics([row])


class ProvenanceTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.encoder = self.root / 'vjepa21-test'
        self.encoder.mkdir()
        self.files = ('config.json', 'model.safetensors', 'modeling_vjepa21.py')
        for name in self.files:
            (self.encoder / name).write_text('locked fixture ' + name)
        self.lock = self.root / 'lock.json'
        self.lock.write_text(json.dumps({'official_source_commit': 'pinned-test-commit', 'encoders': {
            self.encoder.name: {'sha256': {name: sha256_file(self.encoder / name) for name in self.files},
                                'hf_revision': 'pinned-hf-test-revision', 'source_url': 'local-fixture', 'license': 'test'}
        }}))
        self.config = OmegaConf.create({'framework': {'vj2_model': {
            'base_encoder': str(self.encoder), 'provenance_lock': str(self.lock),
        }}})

    def test_config_weights_and_remote_code_are_verified(self):
        identity = verify_encoder_provenance(self.config)
        self.assertEqual(set(identity['sha256']), set(self.files))
        for name in self.files:
            with self.subTest(name=name):
                path = self.encoder / name
                old = path.read_bytes()
                path.write_bytes(b'tampered')
                with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                    verify_encoder_provenance(self.config)
                path.write_bytes(old)

    def test_resume_requires_exact_identity_and_sidecar(self):
        identity = verify_encoder_provenance(self.config)
        checkpoint = self.root / 'checkpoint'
        checkpoint.mkdir()
        with self.assertRaisesRegex(ValueError, 'lacks'):
            assert_resume_identity(checkpoint, identity)
        sidecar = checkpoint / 'encoder_provenance.json'
        sidecar.write_text(json.dumps(identity))
        assert_resume_identity(checkpoint, identity)
        changed = dict(identity, encoder='other-version')
        sidecar.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, 'differs'):
            assert_resume_identity(checkpoint, identity)

    def policy_config(self):
        qwen = self.root / 'qwen'
        qwen.mkdir(exist_ok=True)
        (qwen / 'config.json').write_text('{"hidden_size":2048}')
        (qwen / 'preprocessor_config.json').write_text('{"patch_size":16}')
        success = self.root / 'success.json'
        success.write_text('{"0":true}')
        config = OmegaConf.create(OmegaConf.to_container(self.config, resolve=True))
        config.framework.qwenvl = {'base_vlm': str(qwen), 'expected_image_size': 384}
        config.framework.action_model = {'state_dim': 9, 'action_dim': 9, 'hidden_size': 2048}
        config.framework.subtask = {'enabled': True, 'use_state': True, 'hidden_dim': 512, 'num_classes': 3}
        config.datasets = {'vla_data': {'resolution_size': 384, 'video_resolution_size': 384,
                                       'image_geometry_policy': 'letterbox', 'video_geometry_policy': 'letterbox',
                                       'normalized_state_dims': 9, 'position_scale': 100.,
                                       'final_pose_hold': {'success_path': str(success)}}}
        config.trainer = {'lock_policy_contract': True}
        return config

    def test_optin_policy_contract_rejects_architecture_geometry_and_state_scale_changes(self):
        config = self.policy_config()
        identity = verify_encoder_provenance(config)
        self.assertIn('policy_contract', identity)
        checkpoint = self.root / 'state-checkpoint'
        checkpoint.mkdir()
        sidecar = checkpoint / 'encoder_provenance.json'
        sidecar.write_text(json.dumps(identity))
        assert_resume_identity(checkpoint, identity)
        changes = {'framework.vj2_model.rope_version': 'corrected',
                   'framework.subtask.hidden_dim': 256, 'framework.subtask.use_state': False,
                   'framework.qwenvl.expected_image_size': 224,
                   'datasets.vla_data.resolution_size': 224,
                   'datasets.vla_data.image_geometry_policy': 'square_warp',
                   'datasets.vla_data.normalized_state_dims': 6,
                   'datasets.vla_data.position_scale': 1.}
        for path, value in changes.items():
            changed = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
            OmegaConf.update(changed, path, value)
            with self.subTest(path=path), self.assertRaises(ValueError):
                assert_resume_identity(checkpoint, verify_encoder_provenance(changed))
        old = {key: value for key, value in identity.items() if key != 'policy_contract'}
        sidecar.write_text(json.dumps(old))
        with self.assertRaises(ValueError):
            assert_resume_identity(checkpoint, identity)

    def test_optin_policy_contract_rejects_changed_qwen_processor_and_success_annotations(self):
        config = self.policy_config()
        identity = verify_encoder_provenance(config)
        checkpoint = self.root / 'policy-checkpoint'
        checkpoint.mkdir()
        (checkpoint / 'encoder_provenance.json').write_text(json.dumps(identity))
        for path in (Path(config.framework.qwenvl.base_vlm) / 'preprocessor_config.json',
                     Path(config.datasets.vla_data.final_pose_hold.success_path)):
            old = path.read_bytes()
            path.write_text('{}')
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                assert_resume_identity(checkpoint, verify_encoder_provenance(config))
            path.write_bytes(old)

    def test_unlocked_legacy_config_is_explicitly_disabled(self):
        del self.config.framework.vj2_model.provenance_lock
        self.assertIsNone(verify_encoder_provenance(self.config))
        assert_resume_identity(self.root / 'nonexistent', None)


if __name__ == '__main__':
    unittest.main()
