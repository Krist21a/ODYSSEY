"""Analytical short-step prior for the free-base G1 on a flat floor.

The policy receives body-frame commands, orientation and ideal base velocities.
There is no position reference, contact override or extra force. Its 29 outputs
are position-target offsets relative to the XML's stand keyframe, in radians.
Development range: 0–0.225 m/s forward and approximately ±0.38 rad/s yaw.
"""
import math

import numpy as np


PARAMETERS = (
    "step_s", "crouch", "lift", "stride", "roll_swing", "ankle_pitch",
    "hip_pitch_per_speed", "pitch_p", "pitch_d", "velocity_p",
    "turn_lateral", "roll_p", "roll_d", "lateral_p", "stride_trim",
    "turn_gain", "heading_p", "turn_lateral_per_speed", "turn_gain_per_speed",
)
DEFAULT = np.array([
    .22, .39, .228, 2.13, .0, -.017, .0, .34, .022, .07,
    .345, .0, .0, .0, .12, 1.13, .85, .49, .74,
])
SIGMA = np.array([
    .004, .013, .009, .06, .003, .003, .012, .045, .004, .018,
    .028, .03, .003, .012, .009, .055, .16, .09, .16,
])
# Approximate lead for the joint servos. Use a derivative of the nominal
# trajectory only, leaving measured velocity noise out of the lead term.
_LEAD_S = np.tile([.076, .069, .009, .022, .001, .0], 2)
_LEGS = ((0, 1.), (6, -1.))


class Controller:
    def __init__(self, params=None):
        self.p = np.array(DEFAULT if params is None else params, dtype=float)
        if self.p.shape != DEFAULT.shape or not np.isfinite(self.p).all():
            raise ValueError(f"Expected {len(DEFAULT)} finite gait parameters")
        self.phase = -.5
        self.time = self.v = self.w = self.activity = 0.
        self.last = np.zeros(12)
        self.heading_error = 0.
        self.prev_yaw = None

    def act(self, env, v=0., w=0.):
        (step, bend, lift, stride, sway, bias, hip, kp, kd, kv,
         lateral, kr, dr, kl, trim, turn, kh, side_v, turn_v) = self.p
        step = max(.17, min(.32, step))
        dt = env.dt
        moving = abs(v) + abs(w) > .001
        q = np.zeros(29)
        if not moving and self.time == 0.:
            return q
        a, b, c, d = env.data.qpos[3:7]
        vx, vy, _, wx, wy = env.data.qvel[:5]
        pitch = 2 * (a*c - b*d)
        roll = 2 * (a*b + c*d)
        yaw = math.atan2(2 * (a*d + b*c), 1 - 2 * (d*d + c*c))
        dx = math.cos(yaw)*vx + math.sin(yaw)*vy
        dy = -math.sin(yaw)*vx + math.cos(yaw)*vy
        if self.prev_yaw is not None:
            delta = math.remainder(yaw - self.prev_yaw, 2*math.pi)
            self.heading_error += self.w*dt - delta
            self.heading_error = max(-.20, min(.20, self.heading_error))
        self.prev_yaw = yaw

        self.time += dt
        self.v += .075 * (v - self.v)
        self.w += .075 * (w - self.w)
        self.activity += .075 * (float(moving) - self.activity)
        self.phase += dt * math.pi / step
        s = math.sin(self.phase) * self.activity
        c = math.cos(self.phase) * self.activity
        r = min(self.time / .5, 1.)
        blend = r*r * (3 - 2*r)

        # At nonzero lift this mechanism creeps forward even at zero commanded
        # speed. The stride trim cancels that drift during in-place turns.
        forward = stride*self.v - trim*self.activity
        omega = self.w + kh*self.heading_error
        twist = (turn + turn_v*self.v) * omega
        lateral_speed = (lateral + side_v*self.v) * omega
        for i, side in _LEGS:
            swing = max(0., side*c)
            knee = bend*blend + lift*swing*swing
            span = side*s * (.5*step)
            # Approximate half hip spacing 0.119 m and leg length 0.625 m.
            angle = span * (forward - side*.119*twist) / .625
            q[i] = -.472*knee - angle
            q[i+1] = sway*c + span*lateral_speed/.625
            q[i+2] = span*twist
            q[i+3] = knee
            q[i+4] = -.528*knee + angle
            q[i+5] = -q[i+1]
        q[15] = self.v*s*.2
        q[22] = -q[15]
        u = q.copy()
        u[:12] += _LEAD_S * (q[:12] - self.last) / dt
        self.last[:] = q[:12]
        for i, _ in _LEGS:
            u[i] += hip*self.v
            u[i+4] += bias*blend + kp*pitch + kd*wy + kv*(dx - self.v)
            u[i+5] += kr*roll + dr*wx + kl*dy
        return u
