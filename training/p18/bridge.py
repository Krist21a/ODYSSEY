"""Online transition policy. All smoothing precedes physical actuation.

The incoming Guard controller keeps its own command integration and feedback.
Two-pole causal filters use a third pole for phase compensation. Prediction
uses the actual filtered target, so the observer sees no fictitious impulse.
"""
from pathlib import Path
from functools import lru_cache
import math
import numpy as np
import guard
from flow import bound

WORK=Path(__file__).resolve().parent/'work_bridge'
# Legs, ankles, waist, arms. Alpha of cascaded low-pass sections,
# phase compensation, extra transition smoothing, swing shape and toe lift.
START=np.array([.647,.702,.463,.362,
                1.54,1.49,1.21,.89,
                .10,.045,.091,.052,
                .003,.002,.001, .84,.32,.0,.0,.0])
SCALE=np.array([.074,.062,.086,.060,
                .23,.24,.23,.26,
                .069,.043,.055,.044,
                .009,.004,.004, .22,.16,.005,.008,.005])

@lru_cache(maxsize=1)
def default():
    f=WORK/'best.npy'
    return np.load(f) if f.exists() else START

BLOCK=np.array([0,0,0,0,1,1,0,0,0,0,1,1,2,2,2]+[3]*14)

class Controller:
    def __init__(self,p=None):
        self.p=p=default() if p is None else p
        self.base=guard.Controller()
        g=self.base.pace
        self.phase=g.base.phase
        self.envelope=self.stress=0.
        self.speed=self.turn=self.old_v=self.old_w=0.
        self.alpha=np.clip(p[:4],[.54,.59,.29,.21],[.90,.92,.83,.74])[BLOCK]
        self.lead=np.clip(p[4:8],[.82,.92,.7,.42],[1.99,1.99,1.86,1.78])[BLOCK]
        self.extra=np.clip(p[8:12],0.,[.18,.13,.15,.115])[BLOCK]
        self.transient=self.prev=0.
        self.f1=self.f2=self.f3=None
        g.pf[11]+=bound(p[12],-.018,.025)
        g.pf[12]+=bound(p[13],-.012,.012)
        g.pf[14]+=bound(p[14],-.009,.011)
        g.pf[18]+=bound(p[17],-.014,.014)
        g.base.p[17]+=bound(p[18],-.020,.020)
        g.base.p[16]+=bound(p[19],-.006,.009)
    def act(self,e,v=0.,w=0.):
        ctrl=self.base
        p=self.p
        raw=ctrl.act(e,v,w)
        self.phase=ctrl.pace.base.phase
        self.stress=ctrl.gate
        # Preserve the external command even if a compensation step is needed.
        on=float(abs(v)+abs(w)>.0001)
        self.prev+=.15*(on-self.prev)
        self.envelope+=.17*(self.prev-self.envelope)
        self.speed+=.12*(v-self.speed)
        self.turn+=.12*(w-self.turn)
        change=min(1.,abs(v-self.old_v)*5.+abs(w-self.old_w)*2.2)
        self.old_v=v;self.old_w=w
        self.transient=max(change,self.transient*.832)
        if self.f1 is None:
            self.f1=raw.copy();self.f2=raw.copy();self.f3=raw.copy()
            return raw
        alpha=self.alpha-self.extra*self.transient
        self.f1+=alpha*(raw-self.f1)
        self.f2+=alpha*(self.f1-self.f2)
        self.f3+=alpha*(self.f2-self.f3)
        smooth=self.f2+self.lead*(self.f2-self.f3)
        protect=min(1.,self.stress*bound(p[15],.28,1.50)+ctrl.pace.stress*bound(p[16],0.,.94))
        out=smooth+protect*(raw-smooth)
        self.correct_observer(e,out[:15]-raw[:15])
        return out
    def correct_observer(self,e,delta):
        """Notify the observer of any additional target residual on axes 0..14."""
        q=e.data.qpos
        a,b,c,d=q[3:7]
        co=1.-2.*(c*c+d*d)
        si=2.*(a*d+b*c)
        ax,ay,wx,wy=delta@guard.PREDICT[39:54]
        i,j,k,l=self.base.estimate
        self.base.estimate=(i+co*ax-si*ay,j+si*ax+co*ay,k+wx,l+wy)
