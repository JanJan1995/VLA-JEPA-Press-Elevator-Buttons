"""Select the ACT references to execute for one model prediction."""

CHUNK_RADIUS_THRESHOLD_MM = 10.0

MODE = 'act_reference_phase'
ALL_STEPS_MODE = 'act_reference_all'


def execution_mode(settings):
    mode = settings.get('trajectory_mode', MODE) if isinstance(settings, dict) else MODE
    if mode not in (MODE, ALL_STEPS_MODE):
        raise ValueError(f'Unsupported ACT execution mode: {mode}')
    return mode


def reference_indices(count, mode, phase=None, radius_mm=None, *, postprocessed=False):
    if count != 7:
        raise ValueError('ACT execution requires a full seven-step prediction')
    if postprocessed and phase == 3:
        return [0, 2, 4, 6]
    if mode == ALL_STEPS_MODE:
        return list(range(count))
    if mode != MODE or type(phase) is not int or phase not in (1, 2, 3):
        raise ValueError('Phase scheduling requires a validated P1, P2 or P3 prediction')
    if phase == 3 and radius_mm is not None and radius_mm < CHUNK_RADIUS_THRESHOLD_MM:
        return [0, 2, 4, 6]
    return list(range(count)) if phase == 3 else [3, 6]


def execution_description(settings):
    mode = execution_mode(settings)
    schedule = f'P1/P2 执行第4、7步，P3 七点法兰半径<{CHUNK_RADIUS_THRESHOLD_MM:g} mm时执行第1、3、5、7步，否则执行全部7步' if mode == MODE else '各阶段执行全部7步'
    post = settings.get('p3_postprocess', {})
    if post.get('enabled', False):
        schedule += (f"；P3 >{post['deoscillate_threshold']:g} 时去震荡并执行第1、3、5、7步，"
                     f"P3 >{post['compensation_threshold']:g} 时仅第7步J2加{post['last_step_j2_offset_deg']:g}°、"
                     f"J3加{post['last_step_j3_offset_deg']:g}°")
    progress = '每步角度到位后继续' if settings.get('arrival_position_check_enabled',False) else '参考执行完并取得新反馈即继续，不做关节角度容差判定'
    return (f"ACT {schedule}，关节参考速度上限 {settings['task_reference_speed_deg_s']:g}°/s。"
            f"{progress}，J5=0°，MIT＋重力前馈。")
