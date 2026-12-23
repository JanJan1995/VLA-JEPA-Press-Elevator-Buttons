"""Pinned local encoder identity checks for startup and checkpoint resumption."""
import hashlib
import json
from pathlib import Path
from omegaconf import OmegaConf


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def policy_contract(config):
    """Record architecture and preprocessing that must agree on full resume."""
    data = config.datasets.vla_data
    action = config.framework.action_model
    qwen = config.framework.qwenvl
    subtask = config.framework.get('subtask', {})
    model_root = Path(qwen.base_vlm)
    processor_files = {
        name: sha256_file(model_root / name)
        for name in ('config.json', 'preprocessor_config.json', 'processor_config.json')
        if (model_root / name).is_file()
    }
    success_path = data.get('final_pose_hold', {}).get('success_path')
    contract = {
        'schema_version': 2,
        'predictor_rope_version': config.framework.vj2_model.get('rope_version', 'legacy'),
        'qwen_model': str(model_root.resolve()),
        'qwen_processor_sha256': processor_files,
        'qwen_expected_image_size': qwen.get('expected_image_size'),
        'subtask': dict(subtask),
        'action': {key: action.get(key) for key in (
            'action_model_type', 'hidden_size', 'action_dim', 'state_dim',
            'future_action_window_size', 'num_target_vision_tokens')},
        'data': {key: data.get(key) for key in (
            'resolution_size', 'video_resolution_size', 'image_geometry_policy',
            'video_geometry_policy', 'video_sampling_profile', 'video_offsets',
            'action_start_offset', 'action_stride', 'state_key', 'action_key',
            'normalized_state_dims', 'normalized_action_dims', 'position_dims', 'position_scale')},
        'final_pose_hold': dict(data.get('final_pose_hold', {})),
        'success_labels_sha256': sha256_file(success_path) if success_path else None,
    }
    return OmegaConf.to_container(OmegaConf.create(contract), resolve=True)


def verify_encoder_provenance(config):
    lock_path = config.framework.vj2_model.get('provenance_lock')
    if not lock_path:
        return None
    lock = json.loads(Path(lock_path).read_text())
    model_root = Path(config.framework.vj2_model.base_encoder).resolve()
    entry = lock['encoders'].get(model_root.name)
    if entry is None:
        raise ValueError(f'Encoder {model_root.name} is not present in provenance lock')
    verified = {}
    for name, expected in entry['sha256'].items():
        path = model_root/name
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f'Encoder identity mismatch for {path}: expected {expected}, got {actual}')
        verified[name] = actual
    identity = {'encoder': model_root.name, 'sha256':verified, 'hf_revision':entry.get('hf_revision'),
                'source_url':entry.get('source_url'), 'license':entry.get('license'),
                'official_source_commit':lock.get('official_source_commit')}
    if config.get('trainer', {}).get('lock_policy_contract', False):
        identity['policy_contract'] = policy_contract(config)
    return identity


def assert_resume_identity(checkpoint_path, expected):
    if expected is None:
        return
    path = Path(checkpoint_path)/'encoder_provenance.json'
    if not path.is_file():
        raise ValueError('Resume checkpoint lacks encoder_provenance.json; use a verified checkpoint from this migration')
    if json.loads(path.read_text()) != expected:
        raise ValueError('Resume checkpoint encoder or policy contract differs from the locked current configuration')
