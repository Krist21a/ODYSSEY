"""G1 contact kinematics for the fixed horizontal floor. Read immediately after mj_step."""
from math import hypot
import numpy as np
import mujoco as mj


def tangent_speed(row, efc, pyramidal):
    # Rows of J qdot at MuJoCo's material contact point, including angular motion.
    # Pyramidal cone rows encode normal + mu_i*tangent_i and normal - mu_i*tangent_i.
    k = row.efc_address
    if pyramidal:
        mu = row.friction
        return hypot((efc[k] - efc[k+1]) / (2 * mu[0]),
                     (efc[k+2] - efc[k+3]) / (2 * mu[1]))
    return hypot(efc[k+1], efc[k+2])


class FootMeter:
    """Call step after every 2 ms solve or pass stride=10 and sample the last substep.
    Subsampling approximates slip and MUST NOT be used to report peaks or final metrics.
    Across all loaded points slip is normal-force-weighted, instantaneous, unsigned.
    COP is projected along each foot's longitudinal axis, normalized by heel-to-toe
    sphere spacing, then weighted across both feet. Unloaded samples return zeros.
    """
    def __init__(self, m, feet, stride=1, dt=None):
        feet = np.asarray(feet, dtype=int)
        if feet.shape != (2,4) or not np.all(m.geom_type[feet] == mj.mjtGeom.mjGEOM_SPHERE):
            raise ValueError('expected two feet with four spherical contacts each')
        self.m, self.floor = m, m.geom('floor').id
        if m.geom_bodyid[self.floor] != 0 or m.geom_type[self.floor] != mj.mjtGeom.mjGEOM_PLANE:
            raise ValueError('expected stationary ground plane')
        self.inv_bw = 1. / (-m.opt.gravity[2]*m.body_subtreemass[1])
        self.pyr = m.opt.cone == mj.mjtCone.mjCONE_PYRAMIDAL
        self.dt = float(m.opt.timestep*stride if dt is None else dt)
        self.idx = {}
        for s, foot in enumerate(feet):
            xs = m.geom_pos[foot,0]
            for g,x in zip(foot, xs):
                self.idx[int(g)] = (s, x > xs.mean(), int(m.geom_bodyid[g]), xs.min(), 1./np.ptp(xs))
        self.w = np.empty(6)
        self.prev = None
        self.slip = self.peak = self.rate = self.toe = self.impulse = self.cop = 0.

    def step(self, d):
        left = right = toe = weighted = moment = 0.
        efc = d.efc_vel
        floor = self.floor
        contacts = d.contact
        for i in range(d.ncon):
            c = contacts[i]
            g,h = c.geom
            info = self.idx.get(h if g == floor else g if h == floor else None)
            if info is None or c.efc_address < 0: continue
            s, front, body, x0, inv_len = info
            mj.mj_contactForce(self.m, d, i, self.w)
            f = float(self.w[0])
            if f <= 0: continue
            if c.dim < 3: raise ValueError('expected frictional ground contact')
            weighted += f * tangent_speed(c, efc, self.pyr)
            if s: right += f
            else: left += f
            if front: toe += f
            p, b, r = c.pos, d.xpos[body], d.xmat[body]
            x = (p[0]-b[0])*r[0] + (p[1]-b[1])*r[3] + (p[2]-b[2])*r[6]
            moment += f*(x-x0)*inv_len
        total = left + right
        bw = total * self.inv_bw
        inv = 1./total if bw >= .02 else 0.
        slip = weighted * inv
        rate = max(0., (bw-self.prev)/self.dt) if self.prev is not None else 0.
        self.prev = bw
        self.slip += slip*self.dt
        self.peak = max(self.peak,bw)
        self.rate = max(self.rate,rate)
        self.impulse += total*self.dt
        self.toe += toe*self.dt
        self.cop += moment*self.dt
        return slip, bw, toe*inv, moment*inv, left*self.inv_bw, right*self.inv_bw, rate

    def summary(self,distance_m):
        return dict(slip_mm=1e3*self.slip,
                    slip_mm_m=1e3*self.slip/distance_m if distance_m>1.e-6 else None,
                    peak_bw=self.peak, peak_rate_bw_s=self.rate,
                    toe_fraction=self.toe/self.impulse if self.impulse else None,
                    cop_fraction=self.cop/self.impulse if self.impulse else None,
                    impulse_ns=self.impulse, sample_s=self.dt)
