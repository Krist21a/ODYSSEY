"""Causal P1.9 gesture timing and inertial compensation for an existing actor.
No gait clock or cadence settings are changed by this module.
"""
from pathlib import Path
from functools import lru_cache
import math
import numpy as np
import actor18
from actor18 import STAND
WORK=Path(__file__).resolve().parent/'work_coord'
# gesture rate, incoming fade, removal fade, flow alpha, transfer-distance gain,
# release alpha, hand speed lead, hand deceleration, COM position/rate errors,
# leg compensation and residual tracking of the command path during gestures.
INIT=np.array([1.,.346,.478,.390,.075, .333,.005,.22, .018,.01,.044,.028,
               .11,.08, .04,.13,.14,.08,.0,.0,.01,.01])
SCALE=np.array([.035,.025,.053,.028,.039,.047,.014,.060,.16,.22,.067,.051,
                .26,.22,.048,.086,.14,.089,.16,.14,.013,.012])
def clip(x,a,b):
    return max(a,min(b,x))
@lru_cache(maxsize=1)
def default():
    f=WORK/'best.npy'
    return np.load(f) if f.is_file() else INIT
class Controller:
    def __init__(self,actor=None,p=None):
        self.actor=actor if actor is not None else actor18.Controller()
        self.p=default() if p is None else p
        self.base=self.actor.base
        self.phase=self.actor.phase
        self.cue=0
        self.age=0.
        self.gain=0.
        self.previous=np.zeros(2)
        self.vel=np.zeros(2)
        self.shift=np.zeros(2)
        self.prevarm=self.armrate=None
        self.rx=self.ry=self.theta=None
    def before(self,e,v=0.,w=0.,cue=0):
        z=self.p;a=self.actor
        # Keep phase speed fixed between cue changes; perturbing it during a
        # gesture would move the sampling point discontinuously.
        if cue!=self.cue:
            self.age=0.
            a.p[1]=clip(z[0],.946,1.078)
            a.p[2]=clip(z[1],.25,.41) if cue else clip(z[2],.367,.615)
            a.p[19]=clip(z[4],-.018,.205)
            self.cue=cue
        self.age+=e.dt
        a.p[3]=clip(z[3],.308,.485) if cue else clip(z[5],.260,.43)
        if self.theta is None:
            q=e.data.qpos
            self.rx,self.ry=q[0],q[1]
            r,i,j,k=q[3:7]
            self.theta=math.atan2(2*(r*k+i*j),1-2*(j*j+k*k))
        self.rx+=v*e.dt*math.cos(self.theta+w*e.dt*.5)
        self.ry+=v*e.dt*math.sin(self.theta+w*e.dt*.5)
        self.theta+=w*e.dt
    def after(self,e,v,w,cue,out):
        a=self.actor;z=self.p
        self.phase=a.phase
        g=a.base
        self.gain+=.14*((1. if cue else 0.)-self.gain)
        if self.prevarm is None:
            self.prevarm=out[15:].copy();self.armrate=np.zeros(14)
        if self.gain<1e-5 and a.hold[1]<1e-5:
            self.prevarm[:]=out[15:]
            self.armrate.fill(0.)
            self.previous.fill(0.);self.shift.fill(0.);self.vel.fill(0.)
            return out
        q=e.data.qpos;dt=e.dt
        power=1.-.79*g.stress
        # Continuous inertial redistribution. The difference between the
        # upper-body pose reconstructed from joints and commanded pose captures
        # the delay of the arm and trunk actuators.
        x=q[19:]-STAND[12:]
        seen=np.sin(x)@a.pred[:17]+(np.cos(x)-1.)@a.pred[17:]
        planned=a.last
        self.vel+=.36*((planned-self.previous)/dt-self.vel)
        self.previous[:]=planned
        error=(seen-planned)*self.gain
        aa,b,c,d=q[3:7]
        co=1-2*(c*c+d*d);si=2*(aa*d+b*c)
        dx=q[0]-self.rx;dy=q[1]-self.ry
        lag=clip(dx*co+dy*si,-.14,.14)*self.gain
        side=clip(dy*co-dx*si,-.14,.14)*self.gain
        moving=g.envelope
        fx=z[8]*planned[0]+z[10]*self.vel[0]+z[12]*error[0]
        fy=z[9]*planned[1]+z[11]*self.vel[1]+z[13]*error[1]
        fx+=z[14]*lag*moving+z[18]*planned[0]*(1.-moving)
        fy+=z[15]*side*moving+z[19]*planned[1]*(1.-moving)
        self.shift[0]+=.32*(clip(fx,-.025,.025)*power-self.shift[0])
        self.shift[1]+=.32*(clip(fy,-.017,.017)*power-self.shift[1])
        fx,fy=self.shift
        delta=np.zeros(15)
        delta[4]=delta[10]=fx;delta[5]=delta[11]=-fy
        delta[0]=delta[6]=-z[16]*fx
        delta[1]=delta[7]=z[17]*fy
        delta[13]=clip(z[20]*self.vel[1],-.015,.015)
        delta[14]=clip(z[21]*self.vel[0],-.02,.02)
        out[:15]+=delta
        g.correct_observer(e,delta)
        # Causal lead during gestures and light velocity damping at their end.
        target=out[15:]+clip(z[6],-.012,.037)*(a.f2[3:]-a.f3[3:])/.04
        rate=target-self.prevarm
        wgt=clip(z[7],.03,.47)*min(1.,self.gain*3.+a.hold[1])*(.53 if cue else 1.)
        self.armrate+= (1.-wgt)*(rate-self.armrate)
        self.prevarm+=self.armrate
        out[15:]=self.prevarm
        return out
    def act(self,e,v=0.,w=0.,cue=0):
        self.before(e,v,w,cue)
        return self.after(e,v,w,cue,self.actor.act(e,v,w,cue))
