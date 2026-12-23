"""Borong serial orchestration adapted from the MC509 Darui H7 client.

An adapter factory `module:function` receives no arguments and returns RobotAdapter.
It must not move the robot at construction or observe(). No Piper HOME code is used.
"""
import argparse
import importlib
import json
import os
import time
from typing import Protocol
import numpy as np
from deploy.borong.client import BorongClient, json_value, validate_response
from deploy.borong.completion import CompletionGate, CompletionResult, create_completion_gate
from deploy.borong.contract import OFFSETS, expand_action
from deploy.borong.trajectory import execution_mode, execution_description, reference_indices, CHUNK_RADIUS_THRESHOLD_MM
from deploy.borong.console import cycle_status, brief_error
from deploy.borong.action_postprocess import deoscillation_enabled


class RobotAdapter(Protocol):
    def observe(self) -> dict:
        """Return RGB, state[5] radian (J1,J2,J3,J4,J6), plus full encoder logs.

        Timestamp must be from THIS client's monotonic clock at image capture;
        cameras/state must be synchronized. No image preprocessing or robot movement.
        """
        ...

    def execute_chunk(self, *, targets_rad, phase, p3_probability=None):
        """Execute phase-selected ACT references, confirming each measured arrival.

        Adapter owns calibration, mechanical limits, MIT feedback and watchdogs.
        Use matched position/velocity references. All commanded targets have J5=0.
        Method must not leave untracked asynchronous motion.
        """
        ...

    def stop(self):
        """Cancel queued motion and hold safely; idempotent, no HOME movement."""
        ...


def load_plugin(spec):
    module, factory = spec.split(':', 1)
    return getattr(importlib.import_module(module), factory)()


def remaining_targets(prediction, captured_at, now):
    """Compatibility helper: all seven waypoints; times are receipt-relative references.

    They no longer expire targets or limit execution duration.
    """
    validate_response(prediction)
    if not np.isfinite([captured_at, now]).all() or captured_at > now:
        raise ValueError('Invalid client monotonic capture timestamp')
    return expand_action(prediction['action']), now + np.asarray(OFFSETS,dtype=float)/30.


def confirm_completion(adapter, gate, task, prediction, completion, *, should_stop=None,
                       trace=None, cycle=None, generation=None, interval_s=1.0):
    """Hold without new VLA actions; verify a positive candidate with fresh frames."""
    if not completion.details.get('hold_for_confirmation'):return completion
    if trace is not None:trace.record('visual_confirmation_begin',cycle=cycle,generation=generation)
    for sample in range(gate.success_window-1):
        if not wait_for_observation(adapter,interval_s,should_stop=should_stop):return None
        observation=adapter.observe()
        if should_stop is not None and should_stop():return None
        if trace is not None:trace.observation(observation,role='confirmation',cycle=cycle,generation=generation)
        completion=gate.confirm(observation=observation,task=task,prediction=prediction)
        if trace is not None:
            trace.record('visual_confirmation',cycle=cycle,generation=generation,sample=sample,
                         status=completion.status,details=completion.details)
        if completion.status=='complete' or completion.details.get('block_preexisting'):return completion
    gate.abandon_confirmation()
    return CompletionResult('unknown',dict(completion.details,hold_for_confirmation=False,
                            discard_action=True,reason='visual confirmation inconclusive; acquire new policy observation'))


def precheck_completion(adapter, gate, observation, task, **kwargs):
    check=getattr(gate,'check_before_inference',None)
    if check is None:return None
    result=check(observation=observation,task=task)
    if result is None:return None
    return confirm_completion(adapter,gate,task,{},result,**kwargs)


def update_shared_completion(gate, observation, task, prediction, prechecked):
    # A was taken before inference while holding the same target. It may be
    # older than the old post-inference B limit (19/30 s); do not impose that
    # action-horizon deadline on a held observation. Positive candidates still
    # need fresh confirmation frames. Pause/HOME generations are checked by
    # the interactive caller before using A or executing a returned action.
    captured=float(observation['captured_at_monotonic'])
    if not np.isfinite(captured) or captured>time.monotonic():
        raise ValueError('Invalid shared observation timestamp')
    if prechecked is None:
        return gate.update(observation=observation,task=task,prediction=prediction)
    return gate.update(observation=observation,task=task,prediction=prediction,visual_result=prechecked)


def wait_for_observation(adapter, seconds, *, should_stop=None, trace=None, cycle=None, generation=None):
    """Hold the last target and check health while waiting; no camera reads here."""
    if type(seconds) not in (int, float) or not np.isfinite(seconds) or seconds < 0:
        raise ValueError('observation_settle_s must be finite and nonnegative')
    if seconds == 0:
        return should_stop is None or not should_stop()
    started = time.monotonic()
    if trace is not None:
        trace.record('observation_settle_begin',cycle=cycle,generation=generation,requested_s=seconds)
    while True:
        if should_stop is not None and should_stop():
            if trace is not None:
                trace.record('observation_settle_end',cycle=cycle,generation=generation,
                             elapsed_s=time.monotonic()-started,cancelled=True)
            return False
        adapter.stop()  # Existing SDK hold worker continues; check its health.
        remaining = seconds - (time.monotonic() - started)
        if remaining <= 0:
            if trace is not None:
                trace.record('observation_settle_end',cycle=cycle,generation=generation,
                             elapsed_s=time.monotonic()-started,cancelled=False)
            return True
        time.sleep(min(0.02, remaining))


def run(client, adapter, gate, task, *, execute=False, max_cycles=100, emit=print, trace=None,
        observation_settle_s=0.0):
    if not isinstance(task, str) or not task.strip() or max_cycles < 1:
        raise ValueError('Nonempty task and positive max_cycles required')
    gate.reset()
    if hasattr(client,'begin_task'):client.begin_task()
    if hasattr(adapter, "reset_chunk_history"):
        adapter.reset_chunk_history()
    try:
        for cycle in range(max_cycles):
            wait_for_observation(adapter,observation_settle_s,trace=trace,cycle=cycle)
            observation = adapter.observe()
            if observation['captured_at_monotonic'] <= getattr(adapter, 'policy_observation_after', -float('inf')):
                continue
            obs_id=trace.observation(observation,role='policy_input',cycle=cycle) if trace is not None else None
            captured = float(observation['captured_at_monotonic'])
            prechecked=precheck_completion(adapter,gate,observation,task,trace=trace,cycle=cycle)
            if prechecked is not None:
                if trace is not None:trace.record('visual_precheck',cycle=cycle,input_observation_id=obs_id,
                    status=prechecked.status,details=prechecked.details)
                if prechecked.status=='complete':return 'complete'
                if prechecked.details.get('block_preexisting'):return 'preexisting_light'
                if prechecked.details.get('discard_action'):continue
            request = {key: observation[key] for key in ('global', 'wrist', 'state')}
            prediction = client.infer(dict(request, prompt=task))
            if trace is not None:
                trace.record('inference_response',cycle=cycle,input_observation_id=obs_id,prediction=prediction)
            completion = update_shared_completion(gate,observation,task,prediction,prechecked)
            completion = confirm_completion(adapter,gate,task,prediction,completion,trace=trace,cycle=cycle)
            skip_action=completion.status=='complete' or completion.details.get('discard_action',False) or completion.details.get('block_preexisting',False)
            targets, reference_times = remaining_targets(prediction, captured, time.monotonic())
            radius_mm = adapter.chunk_radius_mm(targets, prediction['phase_number']) if hasattr(adapter, 'chunk_radius_mm') else None
            indices=reference_indices(len(targets),execution_mode(getattr(adapter,'settings',{})), prediction['phase_number'], radius_mm,
                    postprocessed=deoscillation_enabled(getattr(adapter,'settings',{}), prediction['phase_number'], prediction['phase_probabilities'][2]))
            if trace is not None:
                trace.record('cycle_decision',cycle=cycle,captured_at_monotonic=captured,
                             task_rng=prediction.get('task_rng'),remaining_indices=list(range(7-len(targets),7)),
                             targets_rad=targets,reference_times_monotonic=reference_times,completion=completion.status,
                             completion_details=completion.details,action_skipped=skip_action,
                             timing_mode=execution_mode(getattr(adapter,'settings',{})),
                             phase_number=prediction['phase_number'],reference_indices=indices,chunk_radius_mm=radius_mm,completion_observation_id=obs_id)
                adapter.trace_cycle=cycle;adapter.trace_task=prediction.get('task_rng')
            emit(cycle_status(cycle,prediction,gate.entered,completion,skip_action or not execute,indices))
            if completion.status == 'complete':
                return 'complete'
            if completion.details.get('block_preexisting'):return 'preexisting_light'
            if execute and not skip_action:
                if len(targets):
                    motion=adapter.execute_chunk(targets_rad=targets, phase=prediction['phase_number'], p3_probability=prediction['phase_probabilities'][2])
                    if hasattr(gate,'record_chunk_motion'):gate.record_chunk_motion(motion)
                else:
                    adapter.stop()
        return 'cycle_limit'
    finally:
        if execute:
            adapter.stop()


def recovery_control_available(adapter):
    """Never advertise holding/HOME after the control worker has failed."""
    try:
        adapter.stop()  # Health check, not a request to reopen the SDK.
    except Exception as exc:
        try:
            adapter._record('recovery_control_failed',error=str(exc))
        except Exception:
            pass
        print(f'控制反馈不可用，不能保证 MIT 保持，也不能回 HOME；进入 SDK 退出流程，请托稳机械臂。原因：{brief_error(exc)}', flush=True)
        return False
    return True


def recovery_hold(adapter, controls):
    """After non-hardware failures keep refreshing MIT until explicit exit/home."""
    if not recovery_control_available(adapter):
        return False
    print('控制线程当前正常，任务已停止并保持。h 回 initial pose；托稳后 q 退出。', flush=True)
    while not controls.snapshot().quit_requested:
        if not recovery_control_available(adapter):
            return False
        if controls.snapshot().home_requested:
            controls.begin_home()
            try:
                adapter.return_home(should_stop=lambda: controls.snapshot().quit_requested, recovery=True)
            except Exception as exc:
                if not recovery_control_available(adapter):
                    return False
                print(f'回位失败：{brief_error(exc)}；继续保持。', flush=True)
            finally:
                controls.end_home()
        time.sleep(.02)
    return True


def prepare_completion_detector(settings, task, target_floor):
    """Finish CPU YOLO lazy initialization before any SDK/camera is opened."""
    if settings['completion']['detector'] == 'none':
        print('自动亮灯判定未启用；请观察按钮并按 s 暂停。', flush=True)
        return None
    from deploy.borong.yolo_completion import YOLOCompletionDetector
    config=dict(settings['yolo'],target_floor=target_floor)
    count=config.get('warmup_runs',2)
    if type(count) is not int or not 1<=count<=10:
        raise ValueError('yolo.warmup_runs must be an integer in [1,10]')
    print('[判灯] 正在加载并预热 YOLO，尚未连接机械臂。', flush=True)
    detector=YOLOCompletionDetector(config)
    detector.validate_task(task)
    observation={name:np.zeros((480,640,3),dtype=np.uint8) for name in ('global','wrist')}
    timings=[]
    for _ in range(count):
        started=time.perf_counter()
        # Discard synthetic detections; they must not establish a dark baseline
        # or contribute phase/visual confirmations for the real task.
        detector.warmup(observation=observation,task=task)
        timings.append(time.perf_counter()-started)
    detector.startup_warmup_s=timings
    print(f'[判灯] YOLO 预热完成：{count} 次，耗时秒={list(map(lambda x:round(x,3),timings))}；CPU线程={config.get("cpu_threads",1)}。', flush=True)
    return detector


def main():
    from deploy.borong.config import DEFAULT_CONFIG, load_config, resolve_task_prompt
    from deploy.borong.sdk_adapter import BorongAdapter, load_hardware
    from deploy.borong.trace import RunTrace
    from deploy.borong.keyboard_control import TerminalControl, require_terminal
    parser = argparse.ArgumentParser(description='Borong 串行推理；J5 目标固定 0°')
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check', action='store_true', help='只读检查文件、相机身份和依赖，不打开硬件')
    modes.add_argument('--handshake', action='store_true', help='只连接模型服务验证协议，不打开硬件')
    modes.add_argument('--execute', action='store_true', help='连接双相机/机械臂并回 initial pose')
    parser.add_argument('--no-press-assist', action='store_true', help='关闭自动补压，保留运动中 YOLO 判灯（当前默认关闭）')
    parser.add_argument('--host')
    parser.add_argument('--port', type=int)
    parser.add_argument('--target-floor', type=int)
    parser.add_argument('--max-cycles', type=int, default=None)
    parser.add_argument('--completion-detector', choices=['none', 'yolo'], default=None)
    args = parser.parse_args()
    from deploy.borong.press_assist import MOTION_P3_THRESHOLD, LIGHT_SAMPLE_PERIOD_S, CENTER_ARRIVAL_TOLERANCE_MM, PRESS_DELTA_X_M, PRESS_WINDOW_SIZE, PRESS_REQUIRED_HITS, PRESS_P3_THRESHOLD
    settings = load_config(args.config)
    for name in ('host', 'port', 'target_floor', 'max_cycles'):
        if getattr(args, name) is not None:
            settings['client'][name] = getattr(args, name)
    if args.completion_detector is not None:
        settings['completion']['detector'] = ('none' if args.completion_detector == 'none'
                                             else 'deploy.borong.yolo_completion:create_detector')
    settings['client']['press_assist'] = (settings['client']['press_assist'] and not args.no_press_assist
                                           and settings['completion']['detector'] != 'none')
    cfg = settings['client']
    task = resolve_task_prompt(cfg['target_floor'])
    cfg['prompt'] = task
    if type(cfg['max_cycles']) is not int or cfg['max_cycles'] < 0:
        parser.error('--max-cycles must be nonnegative; 0 means unlimited')
    os.environ['BORONG_CONFIG'] = os.path.abspath(args.config)
    os.environ['BORONG_TARGET_FLOOR'] = str(cfg['target_floor'])
    if args.check:
        # Imports validate CPU dependencies, never load a policy or open SDK/CAN.
        import websockets.sync.client
        from deploy.borong.yolo_completion import check_detector_files
        yolo_check = check_detector_files(settings)
        _, _, io, home, result = load_hardware(settings['sdk'])
        from deploy.borong.control import exit_brake_setting
        print(json.dumps(dict(result, home_degree=np.rad2deg(home),
            j5_command_degree=0., kp=__import__('deploy.borong.control', fromlist=['KP']).KP,
            kd=__import__('deploy.borong.control', fromlist=['KD']).KD,
            execution_mode=execution_mode(settings['sdk']), task_position_targets_only=False,
            arrival_position_check_enabled=settings['sdk']['arrival_position_check_enabled'],
            p3_postprocess=settings['sdk']['p3_postprocess'], press_assist=cfg['press_assist'], automatic_chunk_recovery=settings['sdk']['automatic_chunk_recovery'], press_window_chunks=PRESS_WINDOW_SIZE, press_required_hits=PRESS_REQUIRED_HITS, press_p3_threshold=PRESS_P3_THRESHOLD,
            center_arrival_tolerance_mm=CENTER_ARRIVAL_TOLERANCE_MM, chunk_radius_threshold_mm=CHUNK_RADIUS_THRESHOLD_MM, press_delta_x_mm=1000*PRESS_DELTA_X_M,
            press_arrival_mode="joint_position", light_sample_period_s=LIGHT_SAMPLE_PERIOD_S,
            after_lit_interval_s=settings['completion']['after_lit_interval_s'],
            motion_p3_threshold=MOTION_P3_THRESHOLD, task_velocity_target_mode='matched_reference_then_zero',
            task_reference_speed_deg_s=settings['sdk']['task_reference_speed_deg_s'],
            task_reference_acceleration_deg_s2=settings['sdk']['task_reference_acceleration_deg_s2'],
            task_reference_speed_bounded=True, task_vmax_enforced=False,
            policy_state_unit='radian', policy_joint_order=['J1','J2','J3','J4','J6'],
            yolo=yolo_check, sdk_exit_mode='MODE_BRAKE' if exit_brake_setting(io) else 'MODE_STOP',
            server_verified=False), default=json_value, ensure_ascii=False, indent=2))
        return
    if args.execute:
        require_terminal()
    client = BorongClient(cfg['host'], cfg['port'], timeout=cfg['timeout_s'])
    adapter = trace = None
    try:
        client.check_task_rng()
        if args.handshake:
            print(json.dumps(client.metadata, default=json_value, ensure_ascii=False, indent=2))
            return
        options = settings['completion']
        detector = prepare_completion_detector(settings, task, cfg['target_floor'])
        gate = create_completion_gate(settings, detector, cfg['target_floor'],
            options['phase_threshold'], options['phase_confirmations'], options['success_confirmations'])
        if detector is not None:
            fallback = '开启' if getattr(gate, 'motion_fallback_enabled', False) else '关闭'
            rule = (f"当前 P3 > {MOTION_P3_THRESHOLD:g}，判灯采样间隔 {LIGHT_SAMPLE_PERIOD_S:g} s，"
                    f"首次目标亮灯后本任务使用 {options['after_lit_interval_s']:g} s")
            print(f"[判灯] YOLO 已启用：{rule}；初始相机 {settings['yolo'].get('baseline_camera','global')}，后续 {settings['yolo']['camera']}，独立运动兜底：{fallback}。", flush=True)
        trace = RunTrace(settings, metadata=client.metadata)
        if detector is not None:
            trace.record('yolo_startup_warmup', durations_s=detector.startup_warmup_s,
                         cpu_threads=settings['yolo'].get('cpu_threads',1), hardware_opened=False)
        adapter = BorongAdapter(settings['sdk'], trace=trace)
        from deploy.borong.interactive import run_interactive
        from deploy.borong.press_assist import PressAssist
        press = (PressAssist(adapter, detector, enabled=cfg['press_assist'],
                             after_lit_interval_s=options['after_lit_interval_s'])
                 if detector is not None else None)
        print('[任务策略] 自动补压：' + ('开启' if cfg['press_assist'] else '关闭') +
              '；到位超时：' + ('自动回退' if settings['sdk']['automatic_chunk_recovery'] else '保持，等待人工处理'), flush=True)
        with TerminalControl() as controls:
            try:
                print('连接机械臂后将以 MIT＋重力前馈回 initial pose；J5 固定 0°。', flush=True)
                controls.begin_home()
                adapter.enable_execution(should_stop=lambda: controls.snapshot().quit_requested)
                controls.end_home()
                if controls.snapshot().quit_requested:
                    return
                trace.observation(adapter.observe(), role='startup_home')
                print(execution_description(settings['sdk']),flush=True)
                home_status = '已回初始位姿并保持' if settings['sdk']['arrival_position_check_enabled'] else 'HOME参考执行完并保持（未判定角度到位）'
                print(f'{home_status}：s 开始/暂停/恢复，h 回位，托稳后 q 退出。', flush=True)
                run_interactive(client, adapter, gate, task, controls, max_cycles=cfg['max_cycles'],
                    trace=trace, observation_settle_s=cfg['observation_settle_s'], press=press)
            except KeyboardInterrupt:
                print('收到 Ctrl+C；按既有 SDK 退出流程释放控制。', flush=True)
            except Exception as exc:
                print(f'任务异常：{brief_error(exc)}', flush=True)
                try:
                    trace.record('task_failed', error=str(exc))
                except Exception:
                    pass
                controls.end_home()
                if adapter.worker is not None:
                    if not recovery_hold(adapter, controls):
                        raise SystemExit(1)
                else:
                    raise
    finally:
        try:
            if adapter is not None:
                adapter.close()
        finally:
            try:
                client.close()
            finally:
                if trace is not None:
                    trace.close()


if __name__ == '__main__':
    main()

