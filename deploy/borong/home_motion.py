"""Smooth joint-space position/velocity references without TOPPRA.

HOME and ACT share quintic geometry but use independent configured speed limits.
"""
import math
import numpy as np


class JointMotion:
    method = 'joint_quintic'
    def __init__(self, start, target, *, velocity_deg_s, acceleration_deg_s2, limits_rad):
        self.start = np.asarray(start, dtype=float).copy()
        self.target = np.asarray(target, dtype=float).copy()
        limits = np.asarray(limits_rad, dtype=float)
        if (self.start.shape != (6,) or self.target.shape != (6,) or limits.shape != (6, 2)
                or not np.isfinite(np.r_[self.start, self.target, limits.ravel()]).all()
                or np.any(limits[:, 0] > limits[:, 1])):
            raise ValueError('Joint motion requires finite six-axis endpoints and limits')
        if self.start[4] != 0 or self.target[4] != 0:
            raise ValueError('Joint motion J5 must be zero')
        if (np.any(self.start < limits[:, 0]) or np.any(self.start > limits[:, 1])
                or np.any(self.target < limits[:, 0]) or np.any(self.target > limits[:, 1])):
            raise ValueError('Joint motion endpoint outside joint limits')
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
               for v in (velocity_deg_s, acceleration_deg_s2)):
            raise ValueError('Invalid joint motion limits')
        self.delta = self.target-self.start
        span = float(np.max(np.abs(self.delta)))
        self.duration = max(1.875*span/np.deg2rad(velocity_deg_s),
                            math.sqrt((10/math.sqrt(3))*span/np.deg2rad(acceleration_deg_s2)))
        self.diagnostics = dict(method=self.method, reference_speed_deg_s=velocity_deg_s,
                                reference_acceleration_deg_s2=acceleration_deg_s2)

    def sample(self, seconds, derivative=0):
        if derivative not in (0, 1, 2):
            raise ValueError('Unsupported joint derivative')
        times = np.asarray(seconds, dtype=float)
        if not np.isfinite(times).all():
            raise ValueError('Nonfinite joint sample time')
        if self.duration == 0:
            return np.broadcast_to(self.target if derivative == 0 else np.zeros(6), times.shape+(6,)).copy()
        u = np.clip(times/self.duration, 0., 1.)
        if derivative == 0:
            result = self.start+(10*u**3-15*u**4+6*u**5)[..., None]*self.delta
            return np.where((times >= self.duration)[..., None], self.target, result)
        factor = ((30*u**2-60*u**3+30*u**4)/self.duration if derivative == 1
                  else (60*u-180*u**2+120*u**3)/self.duration**2)
        return factor[..., None]*self.delta


class HomeMotion(JointMotion):
    method = 'home_quintic'


class ActMotion(JointMotion):
    method = 'act_quintic'
