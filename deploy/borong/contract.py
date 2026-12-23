"""Explicit proposed Borong wire contract; never infer units from magnitude.

The server must advertise this metadata before any hardware is opened. This is
not a claim that a Borong checkpoint/server has already been deployed.
"""
import numpy as np
import hashlib
import json
import re
from pathlib import Path
import yaml
from deploy.borong.compatibility import compatibility_digest

REFERENCE_DIR = Path(__file__).with_name('training_reference')
REFERENCE_CONFIG_SHA256 = hashlib.sha256((REFERENCE_DIR/'train.yaml').read_bytes()).hexdigest()
REFERENCE_IDENTITY = json.loads((REFERENCE_DIR/'deployment_identity.json').read_text())

OFFSETS = [1, 4, 7, 10, 13, 16, 19]
ACTIVE_INDICES = [0, 1, 2, 3, 5]
CONTRACT = {
    'contract': 'borong_joint5_policy_v1',
    'robot': 'Panthera-HT',
    'state_dim': 5,
    'action_dim': 5,
    'state_unit': 'radian',
    'action_unit': 'radian',
    'action_semantics': 'absolute_joint_position',
    'joint_order': ['J1', 'J2', 'J3', 'J4', 'J6'],
    'active_joint_indices': ACTIVE_INDICES,
    'physical_joint_count': 6,
    'action_shape': [1, 7, 5],
    'action_offsets': OFFSETS,
    'training_fps': 30,
    'phase_classes': 3,
    'camera_order': ['global', 'wrist'],
    'image_format': 'HWC_RGB_uint8',
    'j5_target_degree': 0.0,
    'image_geometry_policy': 'letterbox',
    'model_image_size': 384,
    'normalization_location': 'server',
    'compatibility_scheme': 'borong_config_v1',
    'compatibility_sha256': compatibility_digest(yaml.safe_load((REFERENCE_DIR/'train.yaml').read_text())),
    'normalization': 'train_min_max_state_unclipped_action_clipped',
    'normalization_key': 'new_embodiment',
    'normalization_sha256': REFERENCE_IDENTITY['normalization_sha256'],
}


def validate_metadata(metadata):
    if not isinstance(metadata, dict):
        raise ValueError('Server metadata must be a dictionary')
    for key, expected in CONTRACT.items():
        if metadata.get(key) != expected:
            raise ValueError(f'Borong contract mismatch: {key}={metadata.get(key)!r}; expected {expected!r}')
    if metadata.get('inference_rng_mode') != 'task_once' or type(metadata.get('inference_seed')) is not int:
        raise ValueError('Server must advertise task_once RNG and integer inference_seed')
    # Actual file identities are retained in trace metadata. Do not pretend that
    # the exported YAML has the same bytes as the original training invocation.
    for name in ('training_config_sha256', 'dataset_statistics_sha256', 'weights_sha256'):
        if not isinstance(metadata.get(name), str) or re.fullmatch('[0-9a-f]{64}', metadata[name]) is None:
            raise ValueError(f'Missing/invalid actual artifact identity: {name}')


def validate_observation(observation):
    q = np.asarray(observation.get('state'), dtype=float)
    if q.shape != (5,) or not np.isfinite(q).all():
        raise ValueError('State must contain measured J1,J2,J3,J4,J6 in radian')
    if not isinstance(observation.get('prompt'), str) or not observation['prompt'].strip():
        raise ValueError('A training prompt is required')
    for name in ('global', 'wrist'):
        frame = np.asarray(observation.get(name))
        if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
            raise ValueError(f'{name}: expected original RGB uint8 [480,640,3]')


def expand_action(action):
    action = np.asarray(action, dtype=float)
    if action.shape != (1, 7, 5) or not np.isfinite(action).all():
        raise ValueError('Expected [1,7,5] absolute radian targets ordered J1,J2,J3,J4,J6')
    six = np.zeros((7, 6), dtype=float)
    six[:, ACTIVE_INDICES] = action[0]
    return six
