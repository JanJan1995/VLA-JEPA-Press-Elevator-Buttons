"""CPU-only canonical compatibility hashes shared with the future server."""
import copy
import hashlib
import json
import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def compatibility_digest(config):
    data = config['datasets']['vla_data']
    keys = ('CoT_prompt', 'action_key', 'action_start_offset', 'action_stride', 'action_type',
            'expected_action_dim', 'expected_state_dim', 'image_geometry_policy',
            'img_keys', 'normalized_action_dims', 'normalized_arm_dims',
            'normalized_state_dims', 'position_dims', 'position_scale',
            'resolution_size', 'state_key', 'video_geometry_policy',
            'video_resolution_size', 'video_sampling_profile', 'with_state',
            'joint_unit', 'source_joint_unit', 'action_indices', 'state_indices',
            'expected_feature_names', 'sarm_num_classes', 'sarm_stage_target',
            'sarm_stage_padding', 'require_full_horizon', 'treat_action_padding_as_valid')
    framework = copy.deepcopy(config['framework'])
    # File locations are provenance, not the numerical preprocessing/interface.
    for section, fields in [('qwenvl', ['base_vlm']),
                            ('vj2_model', ['base_encoder', 'provenance_lock'])]:
        for key in fields:
            framework.get(section, {}).pop(key, None)
    return digest({'version': 1, 'data': {k: data[k] for k in keys}, 'framework': framework})


def normalization_digest(statistics, key='new_embodiment'):
    selected = {}
    for kind in ('state', 'action'):
        row = statistics[key][kind]
        if (row['feature_indices'] != [0, 1, 2, 3, 5] or row['source_dim'] != 6
                or row['unit'] != 'radian' or row['source_unit'] != 'degree'
                or row['normalization'] != 'min_max' or row['mask'] != [True]*5):
            raise ValueError('Incompatible five-active-joint normalization schema')
        low, high = np.asarray(row['min'], float), np.asarray(row['max'], float)
        if (low.shape != (5,) or high.shape != (5,) or not np.isfinite([low, high]).all()
                or np.any(high <= low)):
            raise ValueError('Invalid normalization bounds')
        selected[kind] = {k: row[k] for k in ('min', 'max', 'mask', 'feature_indices',
                                             'source_dim', 'unit', 'source_unit', 'normalization')}
    return digest({'version': 1, 'key': key, 'statistics': selected,
                   'behavior': 'train_min_max_state_unclipped_action_clipped'})
