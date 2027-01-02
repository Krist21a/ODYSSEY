"""Transient foot placement and transfer timing residual for a P1.9 policy.

Only qpos and qvel enter the feedback calculation. No measured externally
applied forces, collision flags, target trajectory or injected event labels.
"""
import math
import numpy as np

import protect19
import release19


# Threshold for directional innovations, response decay, maximum step time,
# emergency clock coupling, sagittal/lateral swing gains, foot tracking lead,
# fore/aft and lateral CoP bias, transfer knee, outward lift, lateral and
# fore/aft gain blends, swing reactivation, pelvic and knee emergency gains.
INIT = np.array([.065,.946,.255,.72, .140,.155,.026, .138,.126,
                 .69,.34,.26,.025, .57,2.10,2.40])
SCALE = np.array([.008,.018,.027,.22, .072,.085,.014, .095,.092,
                  .32,.24,.22,.17, .24,.43,.55])
LO = np.array([.045,.875,.192,.10, -.050,-.056,0., -.10,-.12,
               -.30,-.28,-.30,-.34, 0.,0.,0.])
HI = np.array([.095,.98,.337,.99, .39,.43,.068, .40,.40,
               1.68,1.11,.88,.58, .89,3.05,3.62])


def clip(x, lo, hi):
    return min(hi, max(lo, x))


class Controller(protect19.Controller):
    """Freeze P1.9 in quiet conditions. Adapt the present and next foot in flight."""

    def __init__(self,p=None):
        family,base = release19.weights()
        if family != 'protected':
            raise ValueError("requires frozen P1.9 protected release")
        super().__init__(base)
        self.params = np.clip(INIT if p is None else p, LO, HI)
        self.initial_gains = self.nominal.copy()
        self.ix = self.iy = 0.
        self.ev = self.dv = 0.
        self.level = 0.
        self.offsets = [(0.,0.),(0.,0.)]
        self.shift = [(0.,0.),(0.,0.)]

    def act(self,e,v=0.,w=0.,cue=0):
        q,u = e.data.qpos,e.data.qvel
        p = self.params
        if self.guard.estimate is None:
            return super().act(e,v,w,cue)
        px,py,_,_ = self.guard.estimate
        dx,dy = u[0]-px,u[1]-py
        # Low-pass the signed innovation in world axes to reject isolated,
        # alternating foot strikes. Keep only a direction supported by two ticks.
        support = (dx*self.ev+dy*self.dv)/max(1.e-7,math.hypot(self.ev,self.dv))
        self.ev,self.dv = .62*self.ev+dx,.62*self.dv+dy
        impulse = math.hypot(self.ev,self.dv)
        alarm = clip((impulse-p[0])/.036,0.,1.)*clip((support-.012)/.022,0.,1.)
        self.level = max(p[1]*self.level,alarm)
        h = min(1.,1.52*self.level)
        if h < 1.e-4:
            if self.level:
                self.level = self.ix = self.iy = 0.
                self.nominal[:] = self.initial_gains
                self.shift = [(0.,0.),(0.,0.)]
                self.offsets = [(0.,0.),(0.,0.)]
            return super().act(e,v,w,cue)

        a,b,c,d = q[3:7]
        co,si = 1.-2.*(c*c+d*d),2.*(a*d+b*c)
        pitch,side = 2.*(a*c-b*d),-2.*(a*b+c*d)
        # Retain a short signed momentum estimate across the remainder of a swing.
        k = .26*alarm
        self.ix = clip((.925-k)*self.ix+k*self.ev,-.225,.225)
        self.iy = clip((.925-k)*self.iy+k*self.dv,-.225,.225)
        fx = self.ix*co+self.iy*si
        fy = self.iy*co-self.ix*si
        g = self.pace
        clock = g.base
        # During an inward step (disturbance driving the pelvis towards
        # its support leg), plant the inner foot sooner to free the outer leg.
        inward = clip(-math.cos(clock.phase)*fy/.082,0.,1.)
        urgency = p[3]*h
        endpoint = max(.196,p[2]*(1.-.16*inward))
        clock.period += urgency*(min(clock.period,endpoint)-clock.period)
        g.tau += urgency*(min(g.tau,endpoint)-g.tau)
        # A catch is also possible while the operator is coming to a stop.
        # Leave the commanded path integrator and upper-body clock intact.
        clock.a = max(clock.a,p[13]*h)
        self.nominal[2:4] = self.initial_gains[2:4]*(1.+p[11]*h)
        self.nominal[:2] = self.initial_gains[:2]*(1.+p[12]*h)
        out = super().act(e,v,w,cue)
        s,c = math.sin(self.phase),math.cos(self.phase)
        tx = clip(h*(p[4]*fx+.105*pitch),-.065,.065)
        ty = clip(h*(p[5]*fy+.105*side),-.065,.065)
        # If rolling onto the support leg, the other foot can remain high
        # even though the nominal swing has ended. Shorten the loaded leg
        # and extend its mate while correcting the orientation of the pelvis.
        tilt = side-.042*u[3]
        catch = h*clip(tilt-clip(tilt,-.058,.058),-.14,.14)
        residual = np.zeros(15)
        for j,sign in ((0,1.),(1,-1.)):
            i = 6*j
            up = clip(sign*c,0.,1.)
            forward = sign*s
            # Update only the swinging leg rapidly. Retain the placement
            # through impact, then gradually release under the trailing foot.
            mix = .47*up+.04
            x0,y0 = self.offsets[j]
            x,y = x0+mix*(tx-x0),y0+mix*(ty-y0)
            self.offsets[j] = x,y
            scale = (.66+.34*forward)/.617
            lastx,lasty = self.shift[j]
            x,y = scale*x,scale*y
            self.shift[j] = x,y
            # Capped servo lead and a length change with zero net pitch.
            lift = up*up*h*clip(p[10]*max(0.,sign*fy)-p[9]*max(0.,-sign*fy),-.19,.14)
            lead = p[6]/e.dt
            residual[i] = -x-clip((x-lastx)*lead,-.045,.045)-.49*lift
            residual[i+1] = y+clip((y-lasty)*lead,-.045,.045)
            residual[i+3] = lift
            residual[i+4] = x-.51*lift+h*p[7]*fx
            residual[i+5] = -y-h*p[8]*fy
            flex = p[15]*catch*sign
            residual[i] -= .49*flex
            residual[i+1] -= p[14]*catch
            residual[i+3] += flex
            residual[i+4] -= .51*flex
            residual[i+5] += .12*p[14]*catch
        self.actor.base.correct_observer(e,residual)
        out[:15] += residual
        return out
