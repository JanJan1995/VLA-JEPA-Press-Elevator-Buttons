"""Panthera six-axis SDK adapter. Construction/checks never open hardware."""
import importlib
import json
from pathlib import Path
import sys
import time
import numpy as np

from deploy.borong.control import ControlWorker, KP, KD, fixed_j5
from deploy.borong.contract import validate_metadata, ACTIVE_INDICES
from deploy.borong.trajectory import reference_indices, execution_mode
from deploy.borong.console import brief_error
from deploy.borong.action_postprocess import prepare_actions
from deploy.borong.snag_relief import SnagDetector, SuspectedSnag, eligible as snag_eligible


class ArrivalTimeout(RuntimeError):
    """Reference finished without meeting position arrival within the allotted time."""


def load_hardware(settings):
    root = Path(settings['sdk_root']).resolve()
    sys.path.insert(0, str(root/'data_collection/src'))
    sys.path.insert(0, str(root/'panthera_python/scripts'))
    from borong_data.hardware import resolve_cameras, preflight
    hardware = json.loads((root/'data_collection/configs/master_hardware.json').read_text())
    for role, serial in settings['expected_camera_serials'].items():
        if hardware['cameras'][role]['serial_number'] != serial:
            raise ValueError(f'{role}: hardware camera identity differs from inference configuration')
    if hardware['robot'].get('j5_hold', {}).get('target_deg') != 0:
        raise ValueError('Hardware configuration must specify J5 zero')
    hardware = resolve_cameras(hardware)
    result = preflight(hardware, root)
    io = importlib.import_module('panthera_io')
    home = io.load_pose(Path(settings['home_pose_path']))
    if home[4] != 0:
        raise ValueError('initial_pose.json J5 must be exactly zero')
    expected = settings['expected_model']
    if io.fingerprint() != expected:
        raise ValueError('SDK/URDF fingerprint changed; review gravity model and update expected_model')
    if np.any(np.deg2rad(settings['home_speed_deg_s']) > io.SPEED):
        raise ValueError('Configured HOME speed exceeds SDK limits')
    if np.any(np.deg2rad(settings['task_reference_speed_deg_s']) > io.SPEED):
        raise ValueError('Configured ACT reference speed exceeds SDK limits')
    return root, hardware, io, home, result


class BorongAdapter:
    def __init__(self, settings, trace=None):
        self.settings = settings
        self.root, self.hardware, self.io, self.home, self.preflight = load_hardware(settings)
        self.trace = trace
        self.trace_cycle = self.trace_task = None
        self.worker = None
        self.cameras = {}
        self.reset_chunk_history()

    def _record(self, kind, *, recovery=False, **data):
        if recovery:
            saved = False
            if self.trace is not None:
                try:
                    self.trace.record(kind, cycle=self.trace_cycle, recovery=True, **data)
                    saved = True
                except Exception:
                    pass
            status = '已记录' if saved else '日志不可用'
            message = brief_error(data['error']) if 'error' in data else {
                'home_begin':'开始回 initial pose', 'home_motion_planned':'回位过渡就绪',
                'recovery_home_feedback':('回位中' if data.get('moving') else '等待停稳'),
                'home_end':('回位完成' if data.get('completed') else '回位已取消')}.get(kind,kind)
            print(f'[恢复/{kind}] {message}（{status}）', flush=True)
        elif self.trace is not None:
            self.trace.record(kind, cycle=self.trace_cycle, **data)

    def validate_server_metadata(self, metadata):
        validate_metadata(metadata)

    def enable_execution(self, should_stop=None):
        from borong_data.master_capture import TimestampedRGBCamera, _clock_mapping
        from teach_control import GRAVITY_LIMIT
        if self.worker is not None:
            raise RuntimeError('Execution already enabled')
        mapping = _clock_mapping()
        # Verify both cameras before opening the SDK/CAN connection.
        for index, (name, config) in enumerate(self.hardware['cameras'].items()):
            camera = TimestampedRGBCamera(config, index, mapping)
            self.cameras[name] = camera
            camera.connect()
            camera.read_with_metadata()
        self.worker = ControlWorker(self.io, GRAVITY_LIMIT, self.settings, self.trace)
        self.worker.start()
        self.return_home(should_stop=should_stop)

    def observe(self):
        if self.worker is None:
            raise RuntimeError('Panthera has no passive SDK observation; use --execute explicitly')
        self._check_trace()
        images, times = {}, {}
        for role, camera in self.cameras.items():
            images[role], times[role] = camera.read_with_metadata(max_age_s=.15)
        state, target, _ = self.worker.snapshot()
        offset = time.monotonic()-time.time()
        stamps = [d['monotonic_s'] for d in times.values()] + list(state[1]+offset)
        now = time.monotonic()
        if now-min(stamps) > .15 or max(stamps)-min(stamps) > self.settings['max_observation_skew_s']:
            raise RuntimeError('Camera/encoder host timestamp skew exceeds limit')
        # Real J5 feedback remains visible; only commanded targets are clamped.
        return dict(**images, state=state[0][ACTIVE_INDICES].astype(np.float32),
                    state_unit='radian', joint_measured_degree=np.rad2deg(state[0]),
                    captured_at_monotonic=min(stamps),
                    camera_times=times, joint_feedback_unix_s=state[1],
                    commanded_deg=np.rad2deg(target))

    def stop(self):
        # Called repeatedly while idle by Darui's serial orchestrator. It checks
        # health without interrupting the independent MIT holding loop.
        if self.worker is not None:
            self.worker.snapshot()

    def _check_trace(self):
        if self.trace is not None:
            self.trace.check()
        if self.worker is not None and self.worker.trace_error is not None:
            raise RuntimeError(f'Trace recording failed; keeping MIT hold: {self.worker.trace_error}')

    def _wait_stopped(self):
        # No new plan can be installed while normal cancellation decelerates.
        deadline = None
        last_stamps = None
        hits = 0
        while True:
            state, _, moving = self.worker.snapshot()
            if not moving:
                if deadline is None:
                    deadline = time.monotonic()+self.settings['arrival_timeout_s']
                if last_stamps is None or np.all(state[1] > last_stamps):
                    hits += 1
                    last_stamps = state[1].copy()
                if hits >= self.settings['arrival_confirmations']:
                    return
                if time.monotonic() > deadline:
                    raise RuntimeError('Stop reference ended without enough fresh joint feedback; holding')
            time.sleep(.02)

    def _move(self, targets, *, speed=None, should_stop=None, timeout=None, recovery=False,
              task=False, act_step=None, press_motion=False, unloading=False, center_arrival=None,
              press_prepare=False, snag_detector=None, snag_relief=False):
        state, previous, _ = self.worker.snapshot()
        if not recovery:
            self._check_trace()
        targets = fixed_j5(targets)
        if targets.shape != (1, 6):
            raise ValueError('Execute one endpoint at a time')
        self.io.within_limits(targets)
        tolerance = np.full(6, self.settings['arrival_tolerance_deg'])
        check_position = self.settings.get('arrival_position_check_enabled', False)
        if snag_relief:
            # Relief follows the agreed reference-finished rule, with fresh
            # feedback; it must not reintroduce a joint-arrival gate.
            check_position = False
        required_feedback = self.settings['arrival_confirmations'] if check_position or center_arrival is not None else 1
        from deploy.borong.home_motion import HomeMotion, ActMotion
        if task:
            if recovery or speed is not None:
                raise ValueError('ACT uses configured reference speed, without recovery override')
            speed = self.settings['task_reference_speed_deg_s']
            acceleration = self.settings['task_reference_acceleration_deg_s2']
            motion_type = ActMotion
        else:
            acceleration = self.settings['home_acceleration_deg_s2']
            motion_type = HomeMotion
        cap = self.settings['task_reference_speed_deg_s' if task else 'home_speed_deg_s']
        if press_motion or press_prepare or center_arrival is not None:
            cap = min(3.,cap)
            acceleration = min(12.,acceleration)
        plan = motion_type(previous, targets[0],
            velocity_deg_s=cap,
            acceleration_deg_s2=.8*acceleration,
            limits_rad=np.column_stack((self.io.LOW, self.io.HIGH)))
        kind = 'direct_target_requested' if task else 'home_motion_planned'
        if snag_relief:
            kind = 'snag_relief_plan'
        if center_arrival is not None:
            kind = 'press_center_plan'
        elif press_prepare:
            kind = 'press_last_step_plan'
        elif press_motion:
            kind = 'press_return_plan' if unloading else 'press_forward_plan'
        self._record(kind,
                     recovery=recovery, act_step=act_step, duration_s=plan.duration,
                     timing_mode=execution_mode(self.settings) if task else 'home_quintic', diagnostics=plan.diagnostics,
                     target_deg=np.rad2deg(targets[0]), reference_targets_deg=np.rad2deg(targets),
                     arrival_tolerance_deg=tolerance, joint_position_checked=check_position,
                     velocity_target_mode='matched_reference_then_zero')
        if should_stop is not None and should_stop():
            return None
        command_stamps = self.worker.install(plan, speed=speed, recovery=recovery, task=task)
        initial = state[0].copy()
        measured_min = measured_max = initial.copy()
        started = time.monotonic()
        arrival_start = None
        hits = 0
        last_stamps = command_stamps
        next_progress = started
        try:
            while True:
                if not recovery:
                    self._check_trace()
                if should_stop is not None and should_stop():
                    return None
                state, reference, moving = self.worker.snapshot()
                if snag_detector is not None:
                    evidence = snag_detector.update(state, reference)
                    if evidence is not None:
                        if snag_detector.options['observe_only']:
                            self._record('snag_suspected', act_step=act_step, observe_only=True,
                                         original_target_deg=np.rad2deg(targets[0]), **evidence)
                        else:
                            # Latch before logging/planning: no further upward
                            # pursuit or deceleration along the blocked path.
                            held = self.worker.hold_current()
                            self._record('snag_suspected', act_step=act_step, observe_only=False,
                                         original_target_deg=np.rad2deg(targets[0]),
                                         relief_origin_deg=np.rad2deg(held), **evidence)
                            evidence['interrupted_execution_s'] = time.monotonic()-started
                            evidence['interrupted_measured_min_deg'] = np.rad2deg(np.minimum(measured_min,state[0])).tolist()
                            evidence['interrupted_measured_max_deg'] = np.rad2deg(np.maximum(measured_max,state[0])).tolist()
                            raise SuspectedSnag(evidence, held)
                cartesian_ok = True
                if center_arrival is not None:
                    distance_mm, tolerance_mm = center_arrival
                    center_error_mm = distance_mm(state[0])
                    cartesian_ok = center_error_mm < tolerance_mm
                if recovery and time.monotonic() >= next_progress:
                    self._record('recovery_home_feedback', recovery=True,
                                 q_measured_deg=np.rad2deg(state[0]), moving=moving)
                    next_progress = time.monotonic()+1.
                measured_min = np.minimum(measured_min, state[0])
                measured_max = np.maximum(measured_max, state[0])
                if not moving:
                    if arrival_start is None:
                        arrival_start = time.monotonic()
                    error_deg = np.rad2deg(state[0]-targets[-1])
                    fresh = last_stamps is None or np.all(state[1] > last_stamps)
                    if fresh:
                        settled = cartesian_ok and (not check_position or np.all(np.abs(error_deg) <= tolerance))
                        hits = hits+1 if settled else 0
                        last_stamps = state[1].copy()
                    if hits >= required_feedback:
                        active = [0, 1, 2, 3, 5]
                        result = dict(completed=True, total_waypoints=len(targets), commanded_waypoints=1,
                            passed_reference_waypoints=len(targets), final_arrival_confirmed=check_position,
                            reference_completed=True, joint_position_checked=check_position,
                            completion_criterion='joint_position' if check_position else 'reference_finished_with_fresh_feedback',
                            final_target_deg=np.rad2deg(targets[-1]).tolist(),
                            final_measured_deg=np.rad2deg(state[0]).tolist(),
                            arrival_tolerance_deg=tolerance.tolist(),
                            final_feedback_unix_s=state[1].tolist(),
                            timing_mode=execution_mode(self.settings) if task else 'home_quintic', final_error_deg=error_deg.tolist(),
                            execution_s=time.monotonic()-started,
                            start_measured_deg=np.rad2deg(initial).tolist(),
                            measured_min_deg=np.rad2deg(measured_min).tolist(),
                            measured_max_deg=np.rad2deg(measured_max).tolist(),
                            planned_span_deg=np.rad2deg(np.ptp(np.vstack([initial, targets]), axis=0))[active].tolist(),
                            measured_span_deg=np.rad2deg(measured_max-measured_min)[active].tolist())
                        self._record('reference_step_finished', recovery=recovery, act_step=act_step,
                                     motion_kind=kind, summary=result)
                        return result
                    if time.monotonic()-arrival_start > self.settings['arrival_timeout_s']:
                        if not check_position and center_arrival is None:
                            raise RuntimeError('Reference finished without fresh joint feedback; continuing MIT hold')
                        stage = {
                            'press_forward_plan': '+X 补压前进',
                            'press_last_step_plan': '补压前第7步',
                            'press_return_plan': '卸载补压',
                            'home_motion_planned': 'HOME',
                        }.get(kind, f'ACT step {act_step}')
                        if center_arrival is not None:
                            stage = f'回 chunk 中心，法兰误差 {center_error_mm:.3f} mm，容差 {tolerance_mm:g} mm'
                        raise ArrivalTimeout(f'Final arrival timeout ({stage}); error [degree]={error_deg.round(3)}; '
                                           f'tolerance [degree]={tolerance}; '
                                           f'连续到位反馈 {hits}/{required_feedback}，本帧新鲜={fresh}; '
                                           f'continuing MIT hold')
                if timeout is not None and time.monotonic()-started > timeout:
                    raise RuntimeError('Home motion timeout; continuing MIT hold')
                time.sleep(.02)
        except SuspectedSnag:
            raise  # Expected local replacement, not a task/motion failure.
        except KeyboardInterrupt:
            self.worker.shutdown.set()
            raise
        except Exception as exc:
            try:
                self._record('motion_failed', recovery=recovery, act_step=act_step,
                             timing_mode=execution_mode(self.settings) if task else 'home_quintic', error=str(exc),
                             target_deg=np.rad2deg(targets[0]), arrival_tolerance_deg=tolerance)
            except Exception:
                pass  # A failed recorder must not replace the original fault.
            raise
        finally:
            if not self.worker.shutdown.is_set():
                self.worker.cancel()
                self._wait_stopped()

    def _relieve_snag(self, snag, original, act_step, should_stop):
        """Replace this endpoint once; the caller continues unmodified later steps."""
        options = self.settings['snag_relief']
        target = snag.held.copy()
        target[1] -= np.deg2rad(options['j2_decrease_deg'])
        target = fixed_j5(target)
        try:
            if should_stop is not None and should_stop():
                self._record('snag_relief_interrupted', act_step=act_step, stage='before_relief')
                return None
            self.io.within_limits(target)
            self._check_trace()
            self._record('snag_relief_begin', act_step=act_step,
                         origin_deg=np.rad2deg(snag.held), target_deg=np.rad2deg(target),
                         original_target_deg=np.rad2deg(original),
                         j2_decrease_deg=options['j2_decrease_deg'])
            print(f'[疑似挂边] 第{act_step}步上移受阻；J2临时减小'
                  f'{options["j2_decrease_deg"]:g}°，其他关节保持。', flush=True)
            result = self._move(target[None], task=True, act_step=act_step,
                                should_stop=should_stop, snag_relief=True)
            if result is None:
                self._record('snag_relief_interrupted', act_step=act_step, stage='during_relief')
                return None
            result = dict(result, snag_replaced=True, original_reference_completed=False,
                          original_target_deg=np.rad2deg(original).tolist(),
                          original_target_error_deg=(np.asarray(result['final_measured_deg'])-np.rad2deg(original)).tolist(),
                          relief_reference_completed=True)
            result['execution_s'] += snag.evidence['interrupted_execution_s']
            for key, fn in [('measured_min_deg', np.minimum), ('measured_max_deg', np.maximum)]:
                result[key] = fn(result[key], snag.evidence['interrupted_'+key]).tolist()
            self._record('snag_relief_complete', act_step=act_step, summary=result,
                         resumed_with_original_later_targets=True)
            print('[卸力] 临时参考执行完，继续后续step。', flush=True)
            return result
        except Exception as exc:
            self._record('snag_relief_failed', act_step=act_step, error=str(exc))
            raise

    def center_move(self, target, stop, distance_mm, tolerance_mm):
        return self._move(target[None], task=True, should_stop=stop,
                          center_arrival=(distance_mm, tolerance_mm))

    def press_prepare_move(self, target, stop):
        return self._move(target[None], task=True, should_stop=stop, act_step=7, press_prepare=True)

    def press_move(self, target, stop, *, unload):
        return self._move(target[None], task=True, should_stop=stop, press_motion=True, unloading=unload)

    def reset_chunk_history(self):
        self.previous_chunk_center = None
        self.prior_chunk_center = None
        self.prior_chunk_cycle = None
        self.previous_chunk_cycle = None
        self.policy_observation_after = -np.inf

    def chunk_geometry(self, targets):
        from deploy.borong.press_assist import Flange, chunk_geometry
        if not hasattr(self, 'flange'):
            self.flange = Flange(self.io)
        return chunk_geometry(fixed_j5(np.asarray(targets, dtype=float)), self.flange)

    def chunk_radius_mm(self, targets, phase):
        return self.chunk_geometry(targets)[1] if phase == 3 else None

    def recover_chunk_timeout(self, error, act_step, should_stop, *, before_current=False):
        if not self.settings.get('automatic_chunk_recovery', False):
            self._record('chunk_timeout_holding', act_step=act_step, error=str(error),
                         automatic_chunk_recovery=False)
            print('[到位超时] 自动回退已关闭，保持并等待人工处理；h 回位，托稳后 q 退出。', flush=True)
            raise error
        center = getattr(self, 'prior_chunk_center' if before_current else 'previous_chunk_center', None)
        source_cycle = getattr(self, 'prior_chunk_cycle' if before_current else 'previous_chunk_cycle', None)
        self._record('chunk_arrival_timeout', act_step=act_step, error=str(error),
                     previous_chunk_cycle=source_cycle, recovery_source='press_last_step' if before_current else 'act_step',
                     previous_center_base_link_m=center)
        if center is None:
            print('[回退] 当前任务尚无可返回的上一完整 chunk，保持并等待人工处理。', flush=True)
            raise error
        self._record('chunk_recovery_begin', act_step=act_step,
                     previous_chunk_cycle=source_cycle, center_base_link_m=center)
        print('[回退] 位置到位超时，正在返回上一个完整 chunk 的法兰中心。', flush=True)
        try:
            state, held, _ = self.worker.snapshot()
            target = self.flange.endpoint(held, state[0], center=center)
            def distance_mm(q):
                return float(1000*np.linalg.norm(self.flange.pose(q)[:3,3]-center))
            from deploy.borong.press_assist import CENTER_ARRIVAL_TOLERANCE_MM
            result = self.center_move(target, should_stop, distance_mm, CENTER_ARRIVAL_TOLERANCE_MM)
        except Exception as exc:
            self._record('chunk_recovery_failed', error=str(exc), center_base_link_m=center)
            print('[回退] 自动回退失败，保持并等待人工处理。', flush=True)
            raise
        if result is None:
            self._record('chunk_recovery_interrupted', center_base_link_m=center)
            return None
        if before_current:
            self.previous_chunk_center = center.copy()
            self.previous_chunk_cycle = source_cycle
            self.prior_chunk_center = self.prior_chunk_cycle = None
        self.policy_observation_after = time.monotonic()
        self._record('chunk_recovery_complete', center_base_link_m=center,
                     distance_error_mm=distance_mm(self.worker.snapshot()[0][0]),
                     observation_after_monotonic_s=self.policy_observation_after)
        print('[回退] 已到上一 chunk 中心，正在获取新观测并恢复 VLA。', flush=True)
        result = dict(completed=False, recovered=True, failed_act_step=act_step,
                      observation_after_monotonic_s=self.policy_observation_after)
        self._record('chunk_motion', summary=result)
        return result

    def execute_chunk(self, *, targets_rad, phase=None, p3_probability=None, should_stop=None):
        raw = np.asarray(targets_rad, dtype=float)
        if raw.shape != (7, 6) or not np.isfinite(raw).all():
            raise ValueError('Expected seven six-axis absolute targets')
        # Existing SDK limits apply to both original and postprocessed targets.
        self.io.within_limits(fixed_j5(raw))
        applied, processing = prepare_actions(raw, self.settings, phase, p3_probability)
        self.io.within_limits(applied)
        self._record('action_postprocess', **processing,
                     raw_model_degree=np.rad2deg(raw), applied_model_degree=np.rad2deg(applied))
        if processing['deoscillated']:
            offset = processing['last_step_offset_deg']
            suffix = f"；第7步 J2{offset[1]:+g}°、J3{offset[2]:+g}°" if processing['compensated'] else ''
            print(f'[P3处理] 去震荡，执行1、3、5、7步{suffix}', flush=True)
        mode = execution_mode(self.settings)
        center, radius_mm = self.chunk_geometry(applied)
        indices = reference_indices(len(applied), mode, phase, radius_mm,
                                    postprocessed=processing['deoscillated'])
        self._record('chunk_requested', phase_number=phase, reference_indices=indices,
                     chunk_radius_mm=radius_mm, raw_model_degree=np.rad2deg(raw),
                     applied_model_degree=np.rad2deg(applied), j5_forced_zero=True,
                     action_postprocess=processing)
        start = self.worker.snapshot()[0][0]
        results = []
        for index in indices:
            # Recheck cancellation before each endpoint, including between successive model steps.
            if should_stop is not None and should_stop():
                self._record('chunk_motion', summary=None)
                return None
            try:
                monitor = {}
                options = self.settings.get('snag_relief', {})
                if snag_eligible(options, phase, index+1):
                    monitor['snag_detector'] = SnagDetector(options, lambda q: self.flange.pose(q)[2, 3])
                try:
                    result = self._move(applied[index:index+1], task=True, act_step=index+1,
                                        should_stop=should_stop, **monitor)
                except SuspectedSnag as snag:
                    result = self._relieve_snag(snag, applied[index], index+1, should_stop)
            except ArrivalTimeout as exc:
                return self.recover_chunk_timeout(exc, index+1, should_stop)
            if result is None:
                self._record('chunk_motion', summary=None)
                return None
            results.append(result)
            self._record('direct_target_replaced' if result.get('snag_replaced') else
                         ('direct_target_arrived' if result['final_arrival_confirmed'] else 'direct_target_finished'),
                         act_step=index+1, summary=result)
            errors=np.asarray(result['final_error_deg']);worst=int(np.argmax(np.abs(errors)))
            status = '已替换为卸力目标' if result.get('snag_replaced') else ('已到位' if result['final_arrival_confirmed'] else '参考执行完')
            print(f'[第{index+1}步] {status}，最大偏差 J{worst+1} {errors[worst]:+.2f}°',flush=True)
        active = [0, 1, 2, 3, 5]
        measured_min = np.min([r['measured_min_deg'] for r in results], axis=0)
        measured_max = np.max([r['measured_max_deg'] for r in results], axis=0)
        summary = dict(completed=True, total_waypoints=len(indices), commanded_waypoints=len(results),
                       final_arrival_confirmed=all(r['final_arrival_confirmed'] for r in results),
                       reference_completed=True, joint_position_checked=self.settings.get('arrival_position_check_enabled',False),
                       original_references_completed=not any(r.get('snag_replaced') for r in results),
                       snag_replaced_steps=[indices[i]+1 for i,r in enumerate(results) if r.get('snag_replaced')],
                       timing_mode=mode, phase_number=phase, reference_indices=indices, chunk_radius_mm=radius_mm,
                       final_error_deg=results[-1]['final_error_deg'],
                       execution_s=sum(r['execution_s'] for r in results),
                       planned_span_deg=np.rad2deg(np.ptp(np.vstack([start, applied[indices]]), axis=0))[active].tolist(),
                       measured_span_deg=(measured_max-measured_min)[active].tolist())
        self._record('chunk_motion', summary=summary)
        self.prior_chunk_center = getattr(self, 'previous_chunk_center', None)
        self.prior_chunk_cycle = getattr(self, 'previous_chunk_cycle', None)
        self.previous_chunk_center = center.copy()
        self.previous_chunk_cycle = getattr(self, 'trace_cycle', None)
        return summary

    def return_home(self, should_stop=None, *, recovery=False):
        self.reset_chunk_history()
        self.worker.cancel()
        self._wait_stopped()
        for number in (3, 2, 1):
            print(f'{number} 秒后回 initial pose；当前继续 MIT 保持。', flush=True)
            end = time.monotonic()+1
            while time.monotonic() < end:
                if should_stop is not None and should_stop():
                    return
                self.stop()
                time.sleep(.02)
        self._record('home_begin', recovery=recovery, target_deg=np.rad2deg(self.home))
        try:
            result=self._move(self.home[None], speed=self.settings['home_speed_deg_s'],
                             should_stop=should_stop, timeout=120., recovery=recovery)
        except BaseException as exc:
            if recovery:self._record('home_failed', recovery=True, error=str(exc))
            raise
        self._record('home_end', recovery=recovery, completed=result is not None)

    def close(self):
        try:
            if self.worker is not None:
                self.worker.close()
        finally:
            for camera in self.cameras.values():
                camera.disconnect()


def create_adapter():
    from deploy.borong.config import load_config
    return BorongAdapter(load_config()['sdk'])
