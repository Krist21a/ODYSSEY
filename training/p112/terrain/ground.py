"""P1.12 sole-kinematics terrain estimator. No contacts, applied forces, maps or future inputs."""
import copy
import math
from functools import lru_cache
import numpy as np
import mujoco as mj
from observer110 import Observer,nominal,momentum

@lru_cache(maxsize=1)
def _arena():
    # One independent prediction model per worker. The experiment and old
    # controllers retain their own, immutable templates.
    m=copy.copy(nominal().model)
    floor=m.geom('floor').id
    m.geom_sameframe[floor]=0
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_MIDPHASE)
    bodies=np.array([m.body(side+'_ankle_roll_link').id for side in ('left','right')])
    ids=np.asarray([np.flatnonzero((m.geom_bodyid==id_)&(m.geom_type==mj.mjtGeom.mjGEOM_SPHERE)) for id_ in bodies])
    assert ids.shape==(2,4)
    local=m.geom_pos[ids].reshape(2,2,2,3).mean(axis=2)
    return m,mj.MjData(m),floor,bodies,local

class _TerrainObserver(Observer):
    def __init__(self,ground):
        super().__init__();self.ground=ground
        self.pending=None;self.levels=[]

    def measure(self,e):
        g=self.ground
        if self.previous is None:
            return super().measure(e)
        if g.frame<=8:
            # Short known cold start during initial contact. Flat trajectories
            # have no events here. Keep taking observations throughout.
            return self.age
        if not g.slope and not g.rough:
            b=nominal();m=b.model;d=b.data
        else:
            m,d,idx,_,_=_arena()
            m.geom_quat[idx]=g.plane
            m.geom_pos[idx,2]=g.elevation
        d.qpos[:],d.qvel[:],d.ctrl[:]=self.previous
        d.qacc_warmstart.fill(0.)
        mj.mj_step(m,d,nstep=10)
        vx,vy=momentum(m,d);vz=float(d.subtree_linvel[1,2])
        d.qpos[:]=e.data.qpos;d.qvel[:]=e.data.qvel
        x,y=momentum(m,d)
        self.dx=x-vx;self.dy=y-vy
        self.strength=math.hypot(self.dx,self.dy)
        dz=abs(d.subtree_linvel[1,2]-vz)
        if not g.slope and not (0<self.age<=10) and dz>.014 and dz>self.strength*.40 and g.frame>22:
            g.rough=52
        if self.age>=0:self.age+=1
        if g.rough and not g.slope:
            # During an edge crossing, transient ground prediction errors can exceed
            # a shove. Demand consistent horizontal evidence over three observations.
            self.levels.append((self.dx,self.dy,self.strength))
            self.levels=self.levels[-3:]
            if len(self.levels)==3 and (self.age<0 or self.age>13):
                vals=self.levels
                lo=min(v[2] for v in vals);hi=max(v[2] for v in vals)
                x=sum(v[0] for v in vals);y=sum(v[1] for v in vals)
                if lo>.023 and hi<lo*1.5 and math.hypot(x,y)>.992*sum(v[2] for v in vals):
                    self.age=3;self.jx=x;self.jy=y
            elif 3<self.age<=5:
                self.jx+=self.dx;self.jy+=self.dy
            return self.age
        # A solitary contact-model innovation is insufficient to infer a push.
        if not g.slope:
            if self.strength>.014:
                if self.age<0 or self.age>13:
                    self.age=1;self.jx=self.jy=0.
                self.jx+=self.dx;self.jy+=self.dy
            return self.age
        if self.strength>.017:
            if 0<self.age<=12:
                self.jx+=self.dx;self.jy+=self.dy
            elif self.pending is not None:
                a,b=self.pending
                if self.dx*a+self.dy*b>.6*self.strength*math.hypot(a,b):
                    self.age=2;self.jx=a+self.dx;self.jy=b+self.dy
                    self.pending=None
                else:self.pending=(self.dx,self.dy)
            else:self.pending=(self.dx,self.dy)
        else:self.pending=None
        return self.age

class GroundAdapter:
    # Stance ankle compensation, swing ankle compensation, terrain clearance.
    gains=(.36,.64,1.55)
    def __init__(self,owner):
        self.owner=owner
        owner.tracker=_TerrainObserver(self)
        _arena()
        self.frame=0
        self.slope=False;self.rough=0
        self.plane=np.array([1.,0.,0.,0.])
        self.gradient=np.zeros(2);self.elevation=0.
        self.points=None;self.history=[]
        self.edge=0.;self.level=0.;self.ankle=np.zeros(2);self.streak=np.zeros((2,2),dtype=int)
        self.pitch=0.;self.roll=0.
    def before(self,e):
        self.frame+=1
        m,d,idx,bodies,local=_arena()
        q=e.data.qpos;d.qpos[:]=q
        mj.mj_kinematics(m,d)
        pts=local@d.xmat[bodies].reshape(2,3,3).transpose(0,2,1)+d.xpos[bodies,None,:]
        pts[:,:,2]-=.005
        previous=self.points;self.points=pts
        if previous is None:return
        if 8<=self.frame<=21:
            # Estimate the local plane from forefoot/rearfoot and left/right
            # spans in double support. Reject inconsistent foot alignment.
            a,b,c=(pts[:,1]-pts[:,0]).mean(axis=0)
            u,v,w=(pts[0]-pts[1]).mean(axis=0)
            det=a*v-b*u
            if abs(det)>.01 and np.max(abs(pts[:,:,2]-previous[:,:,2]))<.0017:
                self.history.append(((c*v-w*b)/det,(w*a-c*u)/det))
                sx,sy=np.mean(self.history,axis=0)
                if abs(sx)<.008:sx=0.
                if abs(sy)<.009:sy=0.
                if .008<=math.hypot(sx,sy)<.16:
                    self.gradient[:]=(sx,sy);self.slope=True
                    z=math.sqrt(1.+sx*sx+sy*sy)
                    self.plane[:]=(1.+z,sy,-sx,0.)
                    self.plane/=np.linalg.norm(self.plane)
                    self.elevation=float((pts[:,:,2]-pts[:,:,:2]@self.gradient).mean()+.00009)
        if self.slope:
            a,b,c,d=q[3:7];co=1.-2.*(c*c+d*d);si=2.*(a*d+b*c)
            self.pitch=self.gradient[0]*co+self.gradient[1]*si
            self.roll=self.gradient[1]*co-self.gradient[0]*si
            return
        if self.frame<22:return
        # Infer an unexpected raised edge only when a sole endpoint slows at
        # height and the leg has already descended. Pure swing apices must not count.
        self.rough=max(0,self.rough-1)
        zz=pts[:,:,2]
        if np.max(zz)>.006:
            delta=pts-previous
            stable=(abs(delta[:,:,2])<.00065)&((delta[:,:,0]**2+delta[:,:,1]**2)<.0000026)
            raised=stable & (zz>.006)&(zz<.065)
            self.streak=(self.streak+1)*raised
            if self.rough and np.any(self.streak>=2):
                self.rough=46
                self.edge=min(.045,float(zz[raised].max()))
            if self.rough and np.any(stable):
                self.level=max(.0,min(.06,float(np.min(zz[stable])+.0001)))
            if self.rough:
                for j in (0,1):
                    if np.any(raised[j]):
                        angle=min(.195,max(-.113,(zz[j,1]-zz[j,0])/.17))
                        self.ankle[j]+=.44*(angle-self.ankle[j])
                    else:self.ankle[j]*=.75
        else:
            self.streak.fill(0);self.ankle*=.75
        self.elevation=self.level if self.rough else 0.
    def after(self,e,out,v,w):
        c=self.owner
        if (self.slope and self.frame>23) or self.rough:
            p,r=self.pitch,self.roll
            k0,k1,k2=self.gains
            swing=math.cos(c.phase)*c.pace.base.a
            delta=np.zeros(15)
            for i,d in ((0,1.),(6,-1.)):
                up=max(0.,swing*d)
                knee=k2*up*up*(abs(p)*.28+min(self.rough/35.,1.)*self.edge*.52)
                gain=k0+up*(k1-k0)
                delta[i]=-.49*knee
                delta[i+3]=knee
                delta[i+4]=-.51*knee-gain*p-.075*self.ankle[i//6]
                delta[i+5]=gain*r
            c.actor.base.correct_observer(e,delta)
            out[:15]+=delta
        c.tracker.record(e,out)
        return out
