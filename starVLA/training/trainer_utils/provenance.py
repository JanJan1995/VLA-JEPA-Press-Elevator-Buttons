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
    weighting = config.get("trainer", {}).get("sample_weighting", {})
    from starVLA.dataloader.rabc_tail_padding import resolve_tail_padding
    tail_contract = None
    if weighting.get('enabled', False):
        horizon = action.get('action_horizon', action.get('future_action_window_size', 0) + 1)
        final_offset = data.get('action_start_offset', 0) + (horizon - 1) * data.get('action_stride', 3)
        tail_contract = resolve_tail_padding(weighting.get('tail_padding'), final_offset)
    if tail_contract is not None:
        # Changing the virtual progress curve changes the objective even when
        # tensor shapes, original progress sidecar and model weights are equal.
        contract['rabc_tail_padding'] = dict(tail_contract,
            progress_sha256=sha256_file(weighting['progress_path']),
            kappa=weighting.get('kappa'), statistics_scope=weighting.get('statistics_scope', 'train_episodes'))
    if weighting.get("enabled", False) and weighting.get("statistics_scope") == "retained_train_anchors":
        contract["sample_weighting"] = {
            "version": 1, "type": weighting.get("type", "rabc"),
            "statistics_scope": "retained_train_anchors",
            "progress_sha256": sha256_file(weighting["progress_path"]),
            "head_mode": weighting.get("head_mode", "dense"),
            "chunk_size": weighting.get("chunk_size"), "kappa": weighting.get("kappa"),
            "fallback_weight": weighting.get("fallback_weight", 1.0),
            "require_finite_progress": weighting.get("require_finite_progress", False),
            "epsilon": weighting.get("epsilon", 1e-6),
            "rtc_weight_scope": "whole_chunk_before_prefix_sampling",
        }
    if action.get("rtc_training_max_delay", 0):
        contract["trained_rtc"] = {"version": 1, "max_delay": action.rtc_training_max_delay,
            "flow_clean_time": 1, "loss": "per_sample_valid_postfix_mean",
            "sampling": "uniform_feasible_prefix_including_zero", "eval": "zero_prefix"}
    if "action_token_vocab_size" in config.framework.vj2_model:
        contract["action_token_vocab_size"] = config.framework.vj2_model.action_token_vocab_size
    from starVLA.dataloader.joint_jump_filter import resolve_jump_filter, JUMP_COMPARISON_ATOL_DEG
    threshold = resolve_jump_filter(data.get('joint_jump_filter'))
    if threshold is not None:
        contract['data']['joint_jump_filter'] = {
            'version': 1, 'threshold_deg': threshold,
            'comparison': 'greater_than', 'comparison_atol_deg': JUMP_COMPARISON_ATOL_DEG,
            'scope': 'dense_adjacent_frames_current_to_last_action_or_video',
            'joints': list(data.get('action_indices') or []),
        }
    if data.get("source_joint_unit") is not None:
        contract["data"]["source_joint_unit"] = data.source_joint_unit
        contract["data"]["joint_unit"] = data.get("joint_unit")
    # Missing/false keeps the historical exclusion contract; true changes the
    # objective and must never silently resume an exclusion-policy checkpoint.
    action_padding_supervised = bool(data.get("treat_action_padding_as_valid", False))
    if "final_pose_hold" not in data and str(data.get("padding_strategy", "")).lower() == "first_last":
        action_padding_supervised = True
    if action_padding_supervised:
        contract["action_padding_supervision"] = {
            "version": 1, "policy": "repeat_episode_terminal_target",
            "scope": "requested_action_offsets_after_episode_end",
            "preserve_raw_mask": True,
        }
    # Label semantics are part of strict resume, even with identical model shapes.
    if "sarm_stage_target" in data:
        mode = data.sarm_stage_target
        contract["stage_target"] = {"mode": mode}
        if mode == "action_window_majority":
            padding = data.get("sarm_stage_padding", "exclude")
            if padding not in ("exclude", "repeat_last"):
                raise ValueError(f"Unknown sarm_stage_padding: {padding}")
            contract["stage_target"].update(
                version=2 if padding == "repeat_last" else 1,
                frames="dense_inclusive_action_span", tie_break="earliest_tied_phase",
                empty_window="repeat_terminal_phase" if padding == "repeat_last" else "ignore_index_-100",
                padding=padding)
    # Keep old contracts byte-for-byte compatible when no selection is configured.
    for key in ('action_type', 'joint_unit', 'action_indices', 'state_indices',
                'expected_feature_names', 'sarm_num_classes', 'eval_excluded_episode_ids'):
        if key in data and data.get('action_indices') is not None:
            contract['data'][key] = data[key]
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
