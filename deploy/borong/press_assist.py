"""One bounded press from a latched flange reference in base_link."""
from collections import deque
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from deploy.borong.trajectory import CHUNK_RADIUS_THRESHOLD_MM


CENTER_ARRIVAL_TOLERANCE_MM = 10.0
PRESS_DELTA_X_M = 0.020
PRESS_WINDOW_SIZE = 3
PRESS_REQUIRED_HITS = 2
PRESS_P3_THRESHOLD = 0.8
LIGHT_SAMPLE_PERIOD_S = 1.0
MOTION_P3_THRESHOLD = 0.8


class PressUnavailable(ValueError):
    """No feasible press from this held pose."""


class Flange:
    def __init__(self, io):
        self.kin = io.Kinematics()
        if not self.kin.model.existFrame('link6'):
            raise ValueError('Required flange frame link6 missing')
        self.frame = self.kin.model.getFrameId('link6')
        self.low, self.high = io.LOW, io.HIGH

    def pose(self, angles):
        k = self.kin
        q = k.pin.neutral(k.model)
        q[k.indices] = angles
        k.pin.framesForwardKinematics(k.model, k.data, q)
        return (k.data.oMf[k.base].inverse() * k.data.oMf[self.frame]).homogeneous.copy()

    def endpoint(self, held, measured, *, center=None):
        # Solve and validate the actual command against one absolute XYZ destination.
        active = [0, 1, 2, 3, 5]
        held, measured = (np.asarray(q, dtype=float) for q in (held, measured))
        if (held.shape != (6,) or measured.shape != (6,) or held[4] != 0 or
                not np.isfinite([held, measured]).all()):
            raise PressUnavailable('Invalid held reference or measured pose')
        lower = self.low[active] - held[active]
        upper = self.high[active] - held[active]
        if np.any(lower > 0) or np.any(upper < 0) or np.any(lower >= upper):
            raise PressUnavailable('Insufficient joint travel at the press origin')

        seed = held
        origin = self.pose(held if center is not None else measured)
        displacement = np.array([PRESS_DELTA_X_M, 0., 0.]) if center is None else np.asarray(center) - origin[:3,3]
        if displacement.shape != (3,) or not np.isfinite(displacement).all():
            raise PressUnavailable('Invalid flange destination')
        length = float(np.linalg.norm(displacement))
        if length < 1e-8 and np.linalg.norm(self.pose(held)[:3,3]-origin[:3,3]) < 1e-8:
            return held.copy()
        def cost(values):
            q = seed.copy()
            q[active] += values
            pose = self.pose(q)
            angle = Rotation.from_matrix(origin[:3,:3].T @ pose[:3,:3]).as_rotvec()
            return np.r_[pose[:3,3] - origin[:3,3] - displacement, 0.1*angle]

        solution = least_squares(cost, np.zeros(5), bounds=(lower, upper), gtol=1e-12, max_nfev=80)
        if not solution.success or not np.isfinite(solution.x).all():
            raise PressUnavailable('Flange IK did not converge')
        increment = np.zeros(6)
        increment[active] = solution.x
        command = held + increment
        return command


def chunk_geometry(targets, flange):
    """Return the centroid and radius of all seven predicted base_link flange positions."""
    points = np.array([flange.pose(q)[:3,3] for q in targets])
    if points.shape != (7,3) or not np.isfinite(points).all():
        raise ValueError('Expected seven finite flange predictions')
    center = points.mean(axis=0)
    return center, float(1000*np.max(np.linalg.norm(points-center, axis=1)))


class PressWindow:
    def __init__(self):
        self.radii = deque(maxlen=PRESS_WINDOW_SIZE)
        self.p3_probabilities = deque(maxlen=PRESS_WINDOW_SIZE)
        self.eligible = deque(maxlen=PRESS_WINDOW_SIZE)
        self.clear()

    def clear(self):
        self.hits = 0
        self.radii.clear()
        self.p3_probabilities.clear()
        self.eligible.clear()
        self.radius_mm = None
        self.center = None
        self.last_target = None

    def update(self, prediction, targets, flange, completed):
        if not completed:
            self.clear()
            return False
        targets = np.asarray(targets, dtype=float).copy()
        targets[:,4] = 0.
        self.center, self.radius_mm = chunk_geometry(targets, flange)
        self.last_target = targets[-1].copy()
        p3 = float(prediction['phase_probabilities'][2])
        self.radii.append(self.radius_mm)
        self.p3_probabilities.append(p3)
        qualifies = (self.radius_mm < CHUNK_RADIUS_THRESHOLD_MM
                     and np.float32(p3) > np.float32(PRESS_P3_THRESHOLD))
        self.eligible.append(bool(qualifies))
        self.hits = sum(self.eligible)
        return len(self.radii) == PRESS_WINDOW_SIZE and self.hits >= PRESS_REQUIRED_HITS


class PressAssist:
    def __init__(self, adapter, detector, *, after_lit_interval_s, enabled=True):
        self.adapter = adapter
        self.enabled = enabled
        self.detector = detector
        self.camera = detector.config['camera']
        self.flange = Flange(adapter.io)
        self.window = PressWindow()
        self.origin = None
        self.measured_origin = None
        self.last_image = -np.inf
        self.after_lit_interval_s = after_lit_interval_s
        self.reset_light_sampling()
        self.resume_after = -np.inf

    def reset_light_sampling(self):
        self.light_interval_s = LIGHT_SAMPLE_PERIOD_S
        self.next_light_check = 0.

    def candidate(self, prediction, targets, motion):
        if not getattr(self, 'enabled', True):
            self.window.clear()
            return False
        state, _, moving = self.adapter.worker.snapshot()
        candidate = self.window.update(prediction, targets, self.flange,
                                  bool(motion and motion['completed'] and not moving))
        self.adapter._record('press_window', phase=prediction['phase_number'],
                             p3=float(prediction['phase_probabilities'][2]),
                             radius_mm=self.window.radius_mm, hits=self.window.hits,
                             recent_radii_mm=list(self.window.radii),
                             stable_chunks=sum(r < CHUNK_RADIUS_THRESHOLD_MM for r in self.window.radii),
                             center_base_link_m=self.window.center, last_target_rad=self.window.last_target,
                             required=PRESS_REQUIRED_HITS, window_size=PRESS_WINDOW_SIZE,
                             p3_threshold=PRESS_P3_THRESHOLD,
                             recent_p3_probabilities=list(self.window.p3_probabilities),
                             recent_eligible=list(self.window.eligible),
                             candidate=candidate)
        return candidate

    def watch(self, observation, task, role, trace, cycle, generation):
        stamp = observation['camera_times'][self.camera]['monotonic_s']
        if not np.isfinite(stamp) or stamp <= self.last_image:
            return None
        self.last_image = stamp
        result = self.detector.check(observation=observation, task=task, prediction={})
        if result.status == 'complete':
            self.light_interval_s = self.after_lit_interval_s
        if trace is not None:
            ident = trace.observation(observation, role=role, cycle=cycle, generation=generation)
            trace.record('press_visual', observation_id=ident, role=role, cycle=cycle, generation=generation,
                         camera=self.camera, camera_monotonic_s=stamp, status=result.status, details=result.details,
                         next_light_interval_s=self.light_interval_s)
        return result.status

    def sample_light(self, task, role, trace, cycle, generation):
        started = time.monotonic()
        status = self.watch(self.adapter.observe(), task, role, trace, cycle, generation)
        self.next_light_check = started + self.light_interval_s
        return status

    @staticmethod
    def monitors_chunk(prediction):
        # The response probabilities are float32 on the wire, including exactly 0.8.
        return (prediction['phase_number'] == 3 and
                np.float32(prediction['phase_probabilities'][2]) > np.float32(MOTION_P3_THRESHOLD))

    def motion_lit(self, task, trace, cycle, generation):
        if time.monotonic() < self.next_light_check:
            return False
        return self.sample_light(task, 'in_motion', trace, cycle, generation) == 'complete'

    def vote(self, task, role, trace, cycle, generation, stop):
        from deploy.borong.runtime import wait_for_observation
        settled = time.monotonic()
        self.last_image = max(self.last_image, settled)
        self.next_light_check = settled + self.light_interval_s
        votes = deque(maxlen=5)
        while wait_for_observation(self.adapter, max(0., self.next_light_check - time.monotonic()),
                                   should_stop=stop):
            value = self.sample_light(task, role, trace, cycle, generation)
            if stop():
                break
            if value is None:
                continue
            votes.append(value)
            if votes.count('complete') >= 3:
                return 'lit'
            if len(votes) == 5:
                if votes.count('incomplete') >= 3 and 'complete' not in votes and votes[-1]=='incomplete':
                    return 'dark'
                return 'unknown'
        return 'interrupted'

    def unload(self, stop):
        if self.origin is None:
            return True
        if self.adapter.press_move(self.origin, stop, unload=True) is None:
            return False
        self.resume_after = time.monotonic()
        self.adapter._record('press_unloaded', reference_rad=self.origin)
        self.origin = self.measured_origin = None
        return True

    def go_to_last_step(self, target, stop):
        target = np.asarray(target, dtype=float).copy()
        target[4] = 0.
        self.adapter._record('press_last_step_begin', act_step=7, goal_rad=target,
                             arrival_mode='joint_position')
        if self.adapter.press_prepare_move(target, stop) is None:
            return False
        state = self.adapter.worker.snapshot()[0]
        self.adapter._record('press_last_step_arrived', act_step=7, q_measured_rad=state[0],
                             error_deg=np.rad2deg(state[0]-target),
                             encoder_base_link_m=self.flange.pose(state[0])[:3,3])
        return True

    def attempt(self, task, trace, cycle, generation, stop, emit):
        if not getattr(self, 'enabled', True):
            self.window.clear()
            raise RuntimeError('Automatic press assist is disabled')
        try:
            return self._attempt(task, trace, cycle, generation, stop, emit)
        finally:
            # Every exit starts a fresh three-chunk window, including interruption/failure.
            self.window.clear()
            self.adapter._record('press_window_reset', reason='press_attempt_exit')

    def _attempt(self, task, trace, cycle, generation, stop, emit):
        # All ACT motion is stopped before entering, and there is no VLA request in flight.
        from deploy.borong.sdk_adapter import ArrivalTimeout
        last_target = self.window.last_target
        saw_lit = False
        def stop_on_lit():
            nonlocal saw_lit
            if stop():
                return True
            saw_lit = saw_lit or self.motion_lit(task, trace, cycle, generation)
            return saw_lit
        self.window.clear()
        if stop():
            return 'interrupted'
        try:
            if stop_on_lit() or not self.go_to_last_step(last_target, stop_on_lit):
                if saw_lit and not stop():
                    outcome = self.vote(task, "last_step_lit_confirmation", trace, cycle, generation, stop)
                    self.resume_after = time.monotonic()
                    return outcome
                return 'interrupted'
        except ArrivalTimeout as exc:
            result = self.adapter.recover_chunk_timeout(exc, 7, stop, before_current=True)
            if result is None:
                return 'interrupted'
            self.resume_after = result['observation_after_monotonic_s']
            return 'recovered'
        except PressUnavailable as exc:
            self.adapter._record('press_skipped', reason=str(exc))
            return 'skipped'
        emit('[补压] 已到本轮第 7 步，正在用新的判灯图像确认暗灯。')
        outcome = self.vote(task,'press_candidate',trace,cycle,generation,stop)
        if outcome != 'dark':
            if outcome == 'unknown':
                self.adapter._record('press_skipped', reason='five camera frames inconclusive at last step')
                self.resume_after = time.monotonic()
            return outcome
        state, held, moving = self.adapter.worker.snapshot()
        if stop() or moving:
            return 'interrupted'
        pose = self.flange.pose(state[0])
        try:
            target = self.flange.endpoint(held, state[0])
            return_target = self.flange.endpoint(held, state[0], center=pose[:3,3])
        except PressUnavailable as exc:
            emit(f'[补压] {exc}。重新观测。')
            self.adapter._record('press_skipped', reason=str(exc))
            return 'skipped'
        latest_state, latest_held, moving = self.adapter.worker.snapshot()
        latest_pose = self.flange.pose(latest_state[0])
        if stop() or moving:
            return 'interrupted'
        if not np.array_equal(held, latest_held):
            self.adapter._record('press_skipped', reason='pose changed during flange IK')
            return 'skipped'
        self.origin, self.measured_origin = return_target.copy(), pose.copy()
        self.adapter._record('press_begin', trigger='window', held_rad=held, measured_rad=latest_state[0],
                             origin_base_T_link6=self.measured_origin, goal_rad=target,
                             goal_base_link_m=self.measured_origin[:3,3] + [PRESS_DELTA_X_M, 0., 0.],
                             delta_x_mm=1000*PRESS_DELTA_X_M, arrival_mode="joint_position")
        try:
            result = self.adapter.press_move(target, stop_on_lit, unload=False)
        except ArrivalTimeout as exc:
            self.adapter._record('press_arrival_failed', error=str(exc), arrival_mode='joint_position')
            emit('[补压] 关节位置到位超时，正在卸载本次增量。')
            if not self.unload(stop):
                return 'interrupted'
            return 'arrival_timeout'
        if result is None and (stop() or not saw_lit):
            return 'interrupted'
        state = self.adapter.worker.snapshot()[0]
        delta = 1000*(self.flange.pose(state[0])[:3,3]-self.measured_origin[:3,3])
        self.adapter._record('press_held', encoder_delta_xyz_mm=delta)
        emit('[补压] 保持并复核新图灯态，编码器法兰 ΔX={:+.2f} mm。'.format(delta[0]))
        outcome = self.vote(task,'press_result',trace,cycle,generation,stop)
        if outcome in ('dark','unknown'):
            if not self.unload(stop):
                return 'interrupted'
        return outcome
