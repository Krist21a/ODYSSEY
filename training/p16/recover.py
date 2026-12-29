"""Two-foot capture prior, with a lead step and a shorter following step.

Inputs are only ideal current and past kinematics. Arguments v,w reserve
the common P1.6 interface. The prior recovers from a standing start.
Each instance handles one episode. Output order follows G1 actuator targets.
"""
import math

import mujoco as mj
import numpy as np

# sagittal capture threshold, flight, clearance (knee angle), landing split,
# support leg ratio, dip, pitch feedback, roll feedback, lateral split.
DEFAULT = np.array([.05, .224, .54, .254, .47, .24, .17, .1, .096])
SIGMA = np.array([.004, .012, .05, .021, .043, .038, .036, .036, .012])


_LEAD = np.tile([.086, .058, .020, .023, .007, .007], 2)


class Controller:
    def __init__(self, params=None):
        self.p = DEFAULT.copy() if params is None else np.asarray(params, dtype=float).copy()
        if self.p.shape != DEFAULT.shape or not np.isfinite(self.p).all():
            raise ValueError("Expected a finite nine-element recovery parameter vector")
        self.step = 0
        self.elapsed = -1
        self.leg = 0
        self.target = np.zeros(2)
        self.jac = np.empty((3, 35))
        self.capture = np.zeros(2)
        self.prev = np.zeros(29)
        self.fast = False
        self.ankles = None

    def act(self, env, v=0., w=0.):
        threshold, cycle, knee_lift, length, ratio, crouch, kp, kr, side = self.p
        threshold = max(.025, threshold)
        cycle = max(.135, cycle)
        d = env.data
        mj.mj_jacSubtreeCom(env.model, d, self.jac, 1)
        com = d.subtree_com[1]
        velocity = self.jac @ d.qvel
        if self.ankles is None:
            self.ankles = [env.model.body(s+"_ankle_roll_link").id for s in ("left", "right")]
        feet = d.xpos[self.ankles]
        mid = (feet[0, :2]+feet[1, :2])*.5
        # Linear inverted pendulum estimate relative to the two ankles.
        # Local G1 engineering cases start aligned with the world X axis.
        prior = self.capture
        self.capture = cp = com[:2] - mid + velocity[:2]*math.sqrt(max(com[2], .3)/env.gravity)
        cp[0] -= .005
        if getattr(self, 'step_enabled', True) and self.elapsed < 0 and self.step > 10 and (
                cp[0] < -threshold or cp[0] > threshold*2.30 or abs(cp[1]) > .107):
            # Extend a backward step if the capture point is moving rapidly.
            self.fast = cp[0] < -threshold and cp[0]-prior[0] < -1.225*env.dt
            if self.fast:
                length += .042
            self.leg = int(cp[1] < 0.)
            self.elapsed = 0
            self.target = np.clip(cp / threshold, -1., 1.) * [length, side]
            if cp[0] < -threshold and abs(cp[1]) > .072:
                self.target[0] *= .61
                self.target[1] *= 1.40
            elif abs(cp[1]) > .102:
                self.target[0] = .083 if cp[0] > .055 else 0.
                self.target[1] = math.copysign(length*.641, cp[1])
            elif cp[0] > 0:
                self.target[0] = length*(.39 if cp[0]-prior[0] < .006 else .61)
        if self.fast:
            cycle += .086
            knee_lift += .045
        start = min(1., self.step / 21)
        a = np.zeros(29)
        # Once committed, swing the leading leg and bring the other leg in.
        # The ankle feedback loop remains active on every control tick.
        for leg, i in enumerate((0, 6)):
            k = max(0., min(.52, crouch)) * start
            hx = hy = 0.
            if self.elapsed >= 0:
                t = min(1., self.elapsed * env.dt / max(.12,cycle))
                lift = math.sin(math.pi*t)**2
                s = min(1., t*1.35)
                u = s*s*(3-2*s)
                st = min(1., max(0., (t-.64)*2.4))
                if leg == self.leg:
                    k += knee_lift*lift
                    mult = 1-ratio*st
                else:
                    tt = np.clip((self.elapsed * env.dt-cycle*.771)/.158,0.,1.)
                    k += .365*math.sin(math.pi*tt)**2
                    mult = -ratio*st+.901*tt*tt*(3.-2*tt)
                mult *= min(1.,max(0., 2.41 - (self.elapsed*env.dt/cycle)))
                hx = self.target[0]*u*mult / .609
                hy = self.target[1]*u*mult / .609
                if leg == self.leg:
                    k += u*.15*(1-st)
            a[i] = -.5*k-hx
            a[i+1] = hy
            a[i+3] = k
            a[i+4] = -.5*k+hx+np.clip(kp*cp[0], -.043, .051)-.021*start
            a[i+5] = -hy-np.clip(kr*cp[1], -.029, .029)
        if self.elapsed >= 0:
            # Counter-rotate the waist against swing-leg yaw.
            twist = (.22 if self.leg == 1 else -.22)*(-1 if self.target[0] > 0 else 1)
            a[12] = twist*u*max(0.,min(1., 2.8-self.elapsed*env.dt/cycle))
        self.step += 1
        if self.elapsed >= 0:
            self.elapsed += 1
        # Velocity lead compensates for lag in G1's position actuators.
        da = (a - self.prev) / env.dt
        self.prev = a.copy()
        a[:12] += da[:12] * _LEAD
        return np.clip(a, -1.5, 1.5)
