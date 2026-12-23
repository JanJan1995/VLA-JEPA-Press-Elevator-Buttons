"""Encoder-only suspected-snag detector; no SDK, camera or motion side effects."""
from collections import deque
import math

import numpy as np


def validate_settings(options):
    if not isinstance(options, dict):
        raise ValueError('sdk.snag_relief must be an object')
    for key in ('enabled', 'include_last_step', 'observe_only'):
        if type(options.get(key)) is not bool:
            raise ValueError(f'sdk.snag_relief.{key} must be boolean')
    for key in ('window_s', 'j3_error_deg', 'j3_speed_deg_s', 'j2_decrease_deg'):
        value = options.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'sdk.snag_relief.{key} must be finite and positive')


def eligible(options, phase, act_step):
    return bool(options.get('enabled', False) and phase == 3
                and act_step in range(1, 8)
                and (act_step != 7 or options['include_last_step']))


class SuspectedSnag(RuntimeError):
    def __init__(self, evidence, held):
        super().__init__('Suspected upward snag: replace current ACT step')
        self.evidence = evidence
        self.held = np.asarray(held, dtype=float).copy()


class SnagDetector:
    """One step, one window. Torque is evidence only, never a trigger gate.

    Angles/velocities arrive in radians, z in metres, stamps in SDK seconds.
    Reference movement epsilons only reject floating-point platform noise.
    """
    def __init__(self, options, reference_z):
        validate_settings(options)
        self.options = dict(options)
        self.reference_z = reference_z
        self.samples = deque()
        self.last_stamps = None
        self.emitted = False

    def update(self, state, reference):
        if self.emitted:
            return None
        q, stamps, velocity, torque = (np.asarray(x, dtype=float) for x in state)
        reference = np.asarray(reference, dtype=float)
        if any(a.shape != (6,) or not np.isfinite(a).all()
               for a in (q, stamps, velocity, torque, reference)):
            raise ValueError('Snag observation needs finite six-axis feedback')
        if self.last_stamps is not None:
            if np.any(stamps < self.last_stamps):
                self.samples.clear()
                self.last_stamps = stamps.copy()
                return None
            if not np.all(stamps > self.last_stamps):
                return None  # Never count repeated snapshots as persistence.
            if stamps[2] - self.last_stamps[2] > .15:
                self.samples.clear()  # Same freshness interval as the worker.
        self.last_stamps = stamps.copy()
        z = float(self.reference_z(reference))
        if not math.isfinite(z):
            raise ValueError('Nonfinite flange reference Z')
        now = float(stamps[2])
        self.samples.append(dict(t=now, q=np.rad2deg(q), ref=np.rad2deg(reference),
                                 velocity=np.rad2deg(velocity), torque=torque.copy(), z=z))
        cutoff = now-self.options['window_s']
        while len(self.samples) > 2 and self.samples[1]['t'] <= cutoff:
            self.samples.popleft()
        first, last = self.samples[0], self.samples[-1]
        if len(self.samples) < 3 or now-first['t']+1e-9 < self.options['window_s']:
            return None
        delta = last['ref'][2]-first['ref'][2]
        dz = 1000*(last['z']-first['z'])
        # Require both window progress and current direction to be upward.
        if dz <= 1e-6 or last['z'] <= self.samples[-2]['z']:
            return None
        if abs(delta) <= 1e-4:
            return None
        error = last['ref'][2]-last['q'][2]
        speed = float(np.median([abs(s['velocity'][2]) for s in self.samples]))
        progress = last['q'][2]-first['q'][2]
        # Low median speed alone can miss brief bursts: require net progress to
        # be small as well, using the same speed parameter and window duration.
        net_speed = abs(progress)/(now-first['t'])
        if (np.sign(delta)*error < self.options['j3_error_deg']
                or speed > self.options['j3_speed_deg_s']
                or net_speed > self.options['j3_speed_deg_s']):
            return None
        self.emitted = True
        return dict(window_start_unix_s=first['t'], window_end_unix_s=now,
                    window_duration_s=now-first['t'], sample_count=len(self.samples),
                    reference_dz_mm=dz, reference_j3_delta_deg=float(delta),
                    measured_j3_delta_deg=float(progress), j3_net_speed_deg_s=float(net_speed),
                    j3_error_target_minus_feedback_deg=float(error),
                    j3_median_abs_speed_deg_s=speed,
                    j3_torque_start_nm=float(first['torque'][2]),
                    j3_torque_end_nm=float(last['torque'][2]),
                    j3_torque_peak_abs_nm=float(max(abs(s['torque'][2]) for s in self.samples)),
                    q_measured_deg=last['q'].tolist(), q_reference_deg=last['ref'].tolist(),
                    thresholds=self.options, torque_used_for_trigger=False)
