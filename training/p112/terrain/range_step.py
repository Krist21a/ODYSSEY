"""Experimental extra sensor, excluded from the proprioceptive P1.12 controller.
The software sensor casts vertical rays from virtual mounts over each sole.
The policy never receives world geometry, hit identifiers or terrain labels.
"""
from functools import lru_cache
import math
import numpy as np
import mujoco as mj
from observer110 import nominal,Observer,momentum

@lru_cache(maxsize=1)
def _sole():
    m=nominal().model
    body=np.array([m.body(k+'_ankle_roll_link').id for k in ('left','right')])
    ids=np.asarray([np.flatnonzero((m.geom_bodyid==i)&(m.geom_type==mj.mjtGeom.mjGEOM_SPHERE)) for i in body])
    return m,mj.MjData(m),body,m.geom_pos[ids].copy()

def _anchors(q):
    m,d,bodies,local=_sole()
    d.qpos[:]=q
    mj.mj_kinematics(m,d)
    foot=local@d.xmat[bodies].reshape(2,3,3).transpose(0,2,1)+d.xpos[bodies,None,:]
    a,b,c,d=q[3:7];h=math.atan2(2*(a*d+b*c),1-2*(c*c+d*d))
    pts=foot[None,:,:,:].copy()+np.array([0.,.058,.14])[:,None,None,None]*np.array([math.cos(h),math.sin(h),0.])
    pts[:,:,:,2]+=.155
    return pts

def ray_source(model,data):
    # Static scenery uses visualisation group 0, G1 visuals and colliders use
    # groups 2 and 3. mj_ray requires a writable scratch slot, discarded here.
    mask=np.array([1,0,0,0,0,0],dtype=np.uint8)
    down=np.array([0.,0.,-1.])
    scratch=np.empty(1,dtype=np.int32)
    def read(origins):
        out=np.empty(24)
        for j,x in enumerate(origins.reshape(-1,3)):
            v=mj.mj_ray(model,data,x,down,mask,1,-1,scratch)
            out[j]=round(v,3) if .035<=v<=.38 else np.nan
        return out.reshape(3,2,4)
    return read

class RangeTracker(Observer):
    """Require sustained momentum innovations at a visible edge."""
    def __init__(self):
        super().__init__();self.near=0;self.events=[]
    def measure(self,e):
        if self.previous is None or not self.near:
            return super().measure(e)
        self.near-=1
        body=nominal();m=body.model;d=body.data
        d.qpos[:],d.qvel[:],d.ctrl[:]=self.previous
        # Shift the internal surrogate plane to the measured mean foothold.
        d.qpos[2]-=self.height
        d.qacc_warmstart.fill(0.)
        mj.mj_step(m,d,nstep=10)
        vx,vy=momentum(m,d)
        d.qpos[:]=e.data.qpos;d.qpos[2]-=self.height;d.qvel[:]=e.data.qvel
        x,y=momentum(m,d)
        self.dx=x-vx;self.dy=y-vy;self.strength=math.hypot(self.dx,self.dy)
        if self.age>=0:self.age+=1
        self.events=(self.events+[(self.dx,self.dy,self.strength)])[-4:]
        if len(self.events)==4 and (self.age<0 or self.age>13):
            low=min(u[2] for u in self.events);hi=max(u[2] for u in self.events)
            a=sum(u[0] for u in self.events);b=sum(u[1] for u in self.events)
            if low>.023 and hi<1.30*low and math.hypot(a,b)>.986*sum(u[2] for u in self.events):
                self.age=4;self.jx=a;self.jy=b
        elif self.age==5:
            self.jx+=self.dx;self.jy+=self.dy
        return self.age

class Ranging:
    """Simulation wrapper for separate, explicitly labelled range-sensor tests."""
    coeffs=(.88,4.,4.,.32,.32,.058)
    def __init__(self,controller,model,data):
        self.inner=controller
        self.read=ray_source(model,data)
        self.inner.tracker=RangeTracker()
        self.offset=np.zeros(15)
        self.max_delta=0.;self.exposures=0
        self.stride=np.zeros(2)
    def __getattr__(self,key):
        return getattr(self.inner,key)
    def act(self,e,v=0.,w=0.,cue=0):
        src=_anchors(e.data.qpos)
        distances=self.read(src)
        # Estimate heights relative to the virtual mounts and measured pose;
        # neither the map nor the presence of an obstacle is supplied.
        z=src[:,:,:,2]-distances
        z=np.where(np.isfinite(z),z,0.)
        z=np.clip(z,-.055,.06)
        z[abs(z)<.0015]=0.
        t=self.inner.tracker
        if np.max(abs(z))>.006:
            t.near=28;self.exposures+=1
        t.height=float(np.min(z[0]))
        out=self.inner.act(e,v,w,cue)
        if not t.near and np.max(abs(self.offset))<1.e-6:return out
        c=self.inner
        phase=c.phase
        p=self.coeffs
        sole=z.reshape(3,2,2,2).mean(axis=3)
        now=sole[0].mean(axis=1)
        lift=c.pace.base.a
        extra=np.zeros(15)
        for leg,side in ((0,1.),(1,-1.)):
            a=leg*6
            swing=max(0.,math.cos(phase)*side)*lift
            near=sole[0,leg]*(1.-swing)+swing*sole[1,leg]
            dh=max(0.,float(sole[:,leg,:].max()-now[1-leg]))
            grade=float(near[1]-near[0])/.17
            level=float(near.mean()-now[1-leg])
            knee=np.clip(p[1]*level+p[2]*swing*swing*dh,-.095,.205)
            # Clearance margin over the trailing edge. If a heel would land just
            # behind a raised surface, move the airborne leg forward a few cm.
            advance=min(1.,max(0.,(sole[1,leg,0]-sole[0,leg,0])/.028))
            self.stride[leg]=max(.80*self.stride[leg],advance*swing)
            lead=p[5]*self.stride[leg]
            extra[a]=-.49*knee-lead
            extra[a+3]=knee
            extra[a+4]=-.51*knee-p[0]*grade+lead
            extra[14]+=p[4]*dh
        self.offset+=p[3]*(extra-self.offset)
        self.max_delta=max(self.max_delta,float(np.max(abs(self.offset))))
        out[:15]+=self.offset
        c.actor.base.correct_observer(e,self.offset)
        t.record(e,out)
        return out

# This wrapper is only instantiated for the extra-sensor comparison.
# See terrain/test_ground.py --ranges for a small independent development run.
