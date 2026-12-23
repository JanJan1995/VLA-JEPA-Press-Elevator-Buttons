"""Single-owner MIT control worker, independent of network and camera delays."""
import threading
import time
import traceback
import numpy as np

KP = np.array([39., 85., 71.5, 19.5, 7., 5.])
KD = np.array([3.9, 8.5, 7.15, 1.95, .7, .5])


def fault_text(exc):
    # Diagnostic strings must not own native SDK objects via traceback frames.
    return ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))


def exit_brake_setting(io):
    if hasattr(io, 'CONFIG'):
        import yaml
        config = yaml.safe_load((io.CONFIG.parent/io.ARM['param_file']).read_text())['robot']
    else:
        config = getattr(io, 'ARM', {})  # simulated SDK fixture
    flag = config.get('exit_motor_brake_flag', False)  # native parser default
    if type(flag) is not bool:
        raise ValueError('exit_motor_brake_flag must be boolean')
    return flag


def exit_sdk(robot, *, brake):
    """Send configured exit command on owner thread, before native destruction.

    The installed binding has no close/disable API. Its destructor closes serial
    ports and joins native threads. MODE_BRAKE is not a mechanical lock guarantee.
    """
    errors = []
    try:
        if brake:
            for motor in robot.get_motors():
                try:
                    motor.brake()
                except BaseException as exc:
                    errors.append(fault_text(exc))
            robot.motor_send_cmd()
        else:
            robot.set_stop()
    except BaseException as exc:
        errors.append(fault_text(exc))
    finally:
        try:
            if hasattr(robot, 'Motors'):
                robot.Motors = []
        except BaseException as exc:
            errors.append(fault_text(exc))
    return errors


def fixed_j5(target):
    q = np.asarray(target, dtype=float).copy()
    if q.ndim not in (1, 2) or q.shape[-1] != 6 or not np.isfinite(q).all():
        raise ValueError('Expected six finite joint targets')
    q[..., 4] = 0.
    return q


def mit_step(robot, io, state, target, velocity, gravity_limit):
    target = fixed_j5(target)
    velocity = fixed_j5(velocity)
    io.within_limits(target)
    q, stamps, dq, effort = state
    if np.any(np.abs(velocity) > io.SPEED + 1e-8):
        raise RuntimeError('MIT reference velocity exceeds SDK limit')
    gravity = io.vector(robot.get_Gravity(target))
    feedforward = np.clip(gravity, -gravity_limit, gravity_limit)
    demand = KP*(target-q) + KD*(velocity-dq) + feedforward
    if np.any(np.abs(demand) > io.TORQUE) or np.any(np.abs(effort) > io.TORQUE):
        raise RuntimeError('MIT predicted/measured torque exceeds SDK limit')
    wall = time.time()
    if not robot.pos_vel_tqe_kp_kd(target, velocity, feedforward, KP, KD):
        raise RuntimeError('SDK rejected MIT command')
    state = io.feedback(robot, after=np.maximum(stamps, wall), with_effort=True)
    if np.any(np.abs(state[3]) > io.TORQUE):
        raise RuntimeError('Motor feedback exceeds torque limit')
    return state, dict(gravity_model_nm=gravity, feedforward_nm=feedforward,
                       estimated_command_nm=demand)


class ControlWorker:
    def __init__(self, io, gravity_limit, settings, trace=None):
        self.io, self.gravity_limit, self.settings, self.trace = io, gravity_limit, settings, trace
        self.exit_brake = exit_brake_setting(io)
        self.lock = threading.RLock()
        self.ready = threading.Event()
        self.shutdown = threading.Event()
        self.thread = None
        self.error = None
        self.trace_error = None
        self.cleanup_errors = []
        self.state = None
        self.target = None
        self.plan = None
        self.plan_time = 0.
        self.updated = 0.
        self.speed = float(settings['home_speed_deg_s'])
        self.plan_speed_cap = self.speed
        self.plan_acceleration = float(settings['home_acceleration_deg_s2'])
        self.scale = 1.
        self.moving = False
        self.stopping = False
        self.reference_velocity = np.zeros(6)
        self.recovery_motion = False

    def start(self):
        if self.thread is not None:
            raise RuntimeError('A ControlWorker cannot be started twice')
        self.thread = threading.Thread(target=self._run, name='borong-mit', daemon=True)
        self.thread.start()
        if not self.ready.wait(45):
            raise TimeoutError('SDK initialization timed out')
        self.snapshot()

    def snapshot(self):
        with self.lock:
            if self.error is not None:
                raise RuntimeError(f'Borong control fault: {self.error}')
            if self.state is None or time.monotonic()-self.updated > .15:
                raise RuntimeError('Borong control feedback stale')
            return tuple(np.array(a, copy=True) for a in self.state), self.target.copy(), self.moving

    def install(self, plan, *, speed, recovery=False, task=False):
        with self.lock:
            self.snapshot()
            if self.moving or self.stopping:
                raise RuntimeError('Previous trajectory is still moving/stopping')
            if self.trace_error is not None and not recovery:
                raise RuntimeError('Trace failed; only explicit recovery HOME is allowed')
            if not np.allclose(plan.start, self.target, atol=1e-10, rtol=0):
                raise RuntimeError('Holding target changed during planning')
            if task and recovery:
                raise ValueError('Recovery is only allowed for HOME')
            cap = self.settings['task_reference_speed_deg_s' if task else 'home_speed_deg_s']
            acceleration = self.settings['task_reference_acceleration_deg_s2' if task else 'home_acceleration_deg_s2']
            if not np.isfinite(speed) or not 0 < speed <= cap:
                raise ValueError('Invalid reference speed')
            self.plan_speed_cap, self.plan_acceleration = cap, acceleration
            self.plan, self.plan_time = plan, 0.
            self.speed = float(speed)
            self.scale = speed / cap
            self.moving = True
            self.stopping = False
            self.recovery_motion = recovery
            return self.state[1].copy()

    def hold_current(self):
        """Stop advancing and atomically latch/return the latest encoder pose."""
        with self.lock:
            state, _, _ = self.snapshot()
            target = fixed_j5(state[0])
            self.io.within_limits(target)
            self.target = target
            self.plan = None
            self.reference_velocity = np.zeros(6)
            self.moving = self.stopping = False
            return target.copy()

    def cancel(self):
        # Decelerate the current HOME or ACT reference before holding it.
        with self.lock:
            if self.plan is not None:
                self.stopping = True

    def advance_reference(self, dt):
        """Owner-lock-only stepping; deterministic tests need no wall clock."""
        velocity = np.zeros(6)
        if self.plan is not None:
            cap = self.plan_speed_cap
            rate = .2*self.plan_acceleration/cap
            desired = 0. if self.stopping else self.speed/cap
            old = self.scale
            if self.stopping:
                # qddot = q_tau_tau*r² + q_tau*r_dot. As r falls, the
                # bounded path uses less of A; spend the available remainder
                # on braking instead of unnecessarily limiting it to 20% of A.
                rate = self.plan_acceleration*(1-.8*old*old)/cap
            dt = min(dt, self.settings['control_period_s'])
            ramp = min(dt, abs(desired-old)/rate)
            self.scale = old + np.sign(desired-old)*rate*ramp
            if abs(self.scale-desired) < 1e-12:
                self.scale = desired
            self.plan_time = min(self.plan.duration, self.plan_time +
                                 (old+self.scale)*.5*ramp+self.scale*(dt-ramp))
            self.target = fixed_j5(self.plan.sample(self.plan_time))
            velocity = fixed_j5(self.plan.sample(self.plan_time, 1)*self.scale)
            if self.plan_time >= self.plan.duration or self.scale == 0.:
                self.plan = None
                self.moving = self.stopping = False
                velocity[:] = 0.
        self.reference_velocity = velocity
        return velocity

    def _run(self):
        robot = None
        try:
            robot = self.io.connect()
            state = self.io.feedback(robot, query=True, with_effort=True)
            # Optional legacy startup angle gate; the configured J5 target remains zero.
            if (self.settings.get('arrival_position_check_enabled', False)
                    and abs(state[0][4]) > np.deg2rad(self.settings['arrival_tolerance_deg'])):
                raise RuntimeError(f'J5 must already be within ±{self.settings["arrival_tolerance_deg"]:g} degree of zero before enabling inference')
            with self.lock:
                self.state, self.target = state, fixed_j5(state[0])
                self.updated = time.monotonic()
            self.ready.set()
            last = time.monotonic()
            offset = time.monotonic()-time.time()
            period = self.settings['control_period_s']
            while not self.shutdown.is_set():
                now = time.monotonic()
                dt = now-last
                if dt > .15:
                    raise RuntimeError('Control loop missed its 150 ms deadline')
                if abs(time.monotonic()-time.time()-offset) > .01:
                    raise RuntimeError('Host wall clock changed')
                last = now
                # Serialize plan updates/cancel with the actual send. Network and
                # image code never takes this lock except for a short snapshot.
                with self.lock:
                    velocity = self.advance_reference(dt)
                    state, diagnostic = mit_step(robot, self.io, self.state, self.target, velocity, self.gravity_limit)
                    self.state, self.updated = state, time.monotonic()
                    target = self.target.copy()
                if self.trace is not None and self.trace_error is None:
                    try:
                        self.trace.record('motor_sample', q_target_deg=np.rad2deg(target),
                            q_measured_deg=np.rad2deg(state[0]), joint_error_deg=np.rad2deg(state[0]-target),
                            velocity_deg_s=np.rad2deg(state[2]),
                            velocity_target_deg_s=np.rad2deg(velocity), motor_feedback_nm=state[3],
                            feedback_unix_s=state[1], **diagnostic)
                    except Exception as exc:
                        # Disk/queue failure is not a reason to drop SDK holding.
                        # Cancel ACT pursuit (or decelerate HOME) while MIT continues.
                        with self.lock:
                            self.trace_error = fault_text(exc)
                            if not self.recovery_motion:
                                self.cancel()
                        action = '人工恢复回位继续，使用终端记录' if self.recovery_motion else '取消当前运动并保持'
                        print(f'日志失败，{action}：{exc}', flush=True)
                self.shutdown.wait(max(0., now+period-time.monotonic()))
        except BaseException as exc:
            with self.lock:
                self.error = fault_text(exc)
            self.ready.set()
        finally:
            session_lock = getattr(robot, '_session_lock', None) if robot is not None else None
            if robot is not None:
                self.cleanup_errors.extend(exit_sdk(robot, brake=self.exit_brake))
            # No saved exception owns robot; releasing the final reference invokes
            # native serial close/join on this owner thread.
            robot = None
            # Keep the process lock alive through native destructor/serial join.
            if session_lock is not None:
                try:
                    session_lock.close()
                except BaseException as exc:
                    self.cleanup_errors.append(fault_text(exc))

    def close(self):
        self.shutdown.set()
        if self.thread is not None:
            self.thread.join(2.)
            if self.thread.is_alive():
                raise RuntimeError('SDK thread did not stop; do not start a second controller')
        if self.cleanup_errors:
            raise RuntimeError('SDK exit command failed: ' + '\n'.join(self.cleanup_errors))
