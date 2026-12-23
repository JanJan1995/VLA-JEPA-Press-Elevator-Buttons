"""Shared deployment settings; model geometry/units remain checkpoint contracts."""
import json
import math
import os
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).with_name('config.mc509.json')
FLOOR_TASKS = Path(__file__).with_name('floor_tasks.json')


def resolve_task_prompt(target_floor, explicit_prompt=None):
    """One floor selects both the original training instruction and YOLO target."""
    if type(target_floor) is not int or not 24 <= target_floor <= 35:
        raise ValueError('client.target_floor must be an integer from 24 to 35')
    table = json.loads(FLOOR_TASKS.read_text())
    prompts = table.get('prompts', {})
    if (table.get('schema_version') != 1
            or set(prompts) != {str(f) for f in range(24, 36)}
            or any(not isinstance(p, str) or not p.strip() for p in prompts.values())):
        raise ValueError('Invalid floor_tasks.json training prompt table')
    prompt = prompts[str(target_floor)]
    if explicit_prompt is not None and explicit_prompt != prompt:
        raise ValueError('Prompt is selected by target_floor; remove --prompt or use the exact mapped training text')
    return prompt


def load_config(path=None):
    path=Path(path or os.environ.get('BORONG_CONFIG',DEFAULT_CONFIG)).expanduser().resolve()
    config=json.loads(path.read_text())
    if config.get('schema_version')!=1:raise ValueError('Unsupported deployment config schema')
    for section in ('server','client','completion','sdk','yolo'):
        if not isinstance(config.get(section),dict):raise ValueError(f'Missing config section: {section}')
    # Legacy stored prompts cannot override the selected floor. Do not write the
    # derived value back to disk: target_floor is the only editable task setting.
    config['client']['prompt'] = resolve_task_prompt(config['client'].get('target_floor'))
    for section, key in [('client','press_assist'), ('sdk','automatic_chunk_recovery'), ('sdk','arrival_position_check_enabled')]:
        value = config[section].setdefault(key, False)
        if type(value) is not bool:
            raise ValueError(f'{section}.{key} must be a boolean')
    delay = config['client'].get('observation_settle_s', 0.5)
    if type(delay) not in (int, float) or not math.isfinite(delay) or delay < 0:
        raise ValueError('client.observation_settle_s must be a finite nonnegative number')
    # Superseded by the joint radius/P3 three-chunk window.
    config['completion'].pop('press_phase_chunks', None)
    legacy_period = config['completion'].pop('wrist_after_lit_interval_s', 0.3)
    period = config['completion'].setdefault('after_lit_interval_s', legacy_period)
    if type(period) not in (int, float) or not math.isfinite(period) or period <= 0:
        raise ValueError('completion.after_lit_interval_s must be a finite positive number')
    from deploy.borong.trajectory import execution_mode
    sdk = config['sdk']
    # Old deployment configs do not silently enable new autonomous motion.
    snag = sdk.setdefault('snag_relief', dict(enabled=False, observe_only=False,
        include_last_step=False, window_s=.15, j3_error_deg=1.,
        j3_speed_deg_s=.5, j2_decrease_deg=3.))
    from deploy.borong.snag_relief import validate_settings
    validate_settings(snag)
    post = sdk.setdefault('p3_postprocess', dict(enabled=False,
        deoscillate_threshold=.6, compensation_threshold=.9,
        last_step_j2_offset_deg=3., last_step_j3_offset_deg=3.))
    if not isinstance(post, dict) or type(post.get('enabled')) is not bool:
        raise ValueError('sdk.p3_postprocess.enabled must be a boolean')
    for key in ('deoscillate_threshold', 'compensation_threshold'):
        value = post.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'Invalid sdk.p3_postprocess.{key}')
    if post['compensation_threshold'] < post['deoscillate_threshold']:
        raise ValueError('Compensation threshold must not be below smoothing threshold')
    for key in ('last_step_j2_offset_deg', 'last_step_j3_offset_deg'):
        value = post.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'Invalid sdk.p3_postprocess.{key}')
    execution_mode(sdk)
    if {'task_arrival_tolerance_deg','j5_start_tolerance_deg'} & sdk.keys():
        raise ValueError('Remove separate task/J5 tolerances; HOME and ACT share arrival_tolerance_deg for all joints')
    obsolete = {'task_speed_deg_s', 'task_max_speed_deg_s', 'task_acceleration_deg_s2', 'vmax_deg_s'} & sdk.keys()
    if obsolete:
        raise ValueError(f'Remove obsolete task motion settings; use task_reference_speed_deg_s: {sorted(obsolete)}')
    for key, upper in [('home_acceleration_deg_s2', 114.), ('home_speed_deg_s', float('inf')),
                       ('task_reference_speed_deg_s', float('inf')),
                       ('task_reference_acceleration_deg_s2', 114.),
                       ('arrival_tolerance_deg', math.degrees(.30)),
                       ('arrival_timeout_s', 30.),
                       ('max_observation_skew_s', .15)]:
        value = sdk.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= upper:
            raise ValueError(f'Invalid sdk.{key}: {value}')
    if sdk.get('control_period_s') != .02:
        raise ValueError('Control period must be 20 ms')
    if type(sdk.get('arrival_confirmations')) is not int or not 2 <= sdk['arrival_confirmations'] <= 10:
        raise ValueError('arrival_confirmations must be 2..10')
    return config
