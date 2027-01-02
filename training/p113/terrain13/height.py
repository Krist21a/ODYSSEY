"""Local, simulated elevation sensing and swing-foot redirection for the G1.
Only this sensor is allowed to query mj_ray. The feedback layer sees poses
and quantized ranges, never environment geometry or identifiers."""
import math
import numpy as np
import mujoco as mj
from terrain.range_step import _sole,RangeTracker

_MASK=np.array([1,0,0,0,0,0],np.uint8)
_DOWN=np.array([0.,0.,-1.])
# Approximately 2 cm along the heading, with two lateral samples for each foot.
_X=np.array([0.,.02,.04,.058,.08,.10,.12,.14,.17,.19,.21,.228,.25,.27,.29,.31])
_XGRID=_X[:,None,None,None]

def _array(model,data):
    slot=np.empty(1,np.int32)
    def read(origins):
        ranges=np.empty(origins.shape[:-1])
        flat=ranges.reshape(-1)
        for i,origin in enumerate(origins.reshape(-1,3)):
            r=mj.mj_ray(model,data,origin,_DOWN,_MASK,1,-1,slot)
            flat[i]=round(r,3) if .035<=r<=.42 else np.nan
        return ranges
    return read

class Heights:
    """One instance per episode, called after the body controller at 50 Hz."""
    # Pitch feedback, differential knee, obstacle lift, filter, trunk trim,
    # short/long lead, anticipatory knee, persistence and ankle release.
    par=(.88,4.,4.,.32,.32,.058,.130,.195,.69,.04)
    def __init__(self,m,d):
        self.read=_array(m,d)
        self.m,self.d,self.bodies,self.local=_sole()
        self.off=np.zeros(15)
        self.toe=np.zeros(2)
        self.lift=np.zeros(2)
        self.near=0
        self.tracker=None
        self.max_delta=0.
        self.exposures=0
        self.original=None
        self.grid=np.zeros((16,2,2))

    def scan(self,q):
        self.d.qpos[:]=q
        mj.mj_kinematics(self.m,self.d)
        feet=self.local@self.d.xmat[self.bodies].reshape(2,3,3).transpose(0,2,1)+self.d.xpos[self.bodies,None,:]
        a,b,c,d=q[3:7]
        h=math.atan2(2*(a*d+b*c),1-2*(c*c+d*d))
        front=np.array([math.cos(h),math.sin(h),0.])
        origins=feet[None,:,:2,:]+_XGRID*front
        origins[:,:,:,2]+=.16
        r=self.read(origins)
        z=origins[:,:,:,2]-r
        z=np.clip(np.where(np.isfinite(z),z,0.),-.055,.06)
        z[abs(z)<.0015]=0.
        self.grid=z
        return z.mean(axis=-1)
    def apply(self,c,e,out,v,w,cue):
        s=self.scan(e.data.qpos)
        g=c.ground
        # Wait for the stance-based slope estimator. A continuous slope or
        # flat path must leave both main policy actions and tracker untouched.
        if g.frame<22 or g.slope:return out
        if np.ptp(s)>.006 or (self.tracker is not None and abs(s.mean())>.006):
            self.near=28;self.exposures+=1
        if self.near:
            self.near-=1
            g.rough=max(g.rough,8)
            if self.tracker is None:
                # Preserve the observer's accumulated impulse on the switch.
                # Near an edge use four coherent samples as in the P1.12
                # virtual-range branch, rather than treating an impact as a shove.
                self.original=c.tracker
                t=self.tracker=RangeTracker()
                for name in ('age','jx','jy','dx','dy','strength','previous'):setattr(t,name,getattr(c.tracker,name))
                c.tracker=t
            self.tracker.near=2
            self.tracker.height=float(s[[0,8]].min())
        else:
            if self.tracker is not None:
                for name in ('age','jx','jy','dx','dy','strength','previous'):
                    setattr(self.original,name,getattr(self.tracker,name))
                self.original.levels=[]
                self.original.pending=None
                c.tracker=self.original
                self.tracker=self.original=None
            if np.max(np.abs(self.off))<1.e-6:return out
        n=np.array([s[0],s[8]])
        nxt=np.array([s[3],s[11]])
        now=n.mean(axis=0)
        extra=np.zeros(15)
        p=self.par
        for leg,side in ((0,1.),(1,-1.)):
            a=leg*6
            swing=max(0.,math.cos(c.phase)*side)*c.pace.base.a
            near=n[:,leg]*(1.-swing)+swing*nxt[:,leg]
            dh=max(0.,float(s[:,leg].max()-now[1-leg]))
            grade=float(near[1]-near[0])/.17
            level=float(near.mean()-now[1-leg])
            advance=min(1.,max(0.,(s[3,leg]-s[0,leg])/.028))
            self.toe[leg]=max(.80*self.toe[leg],advance*swing)
            # Distinguish a sustained rise from a small fragment. Lead the
            # airborne heel before the pitch link can reach the riser's lip.
            plateau=min(s[8,leg],s[11,leg],s[15,leg])
            edge=min(1.,max(0.,(plateau-s[0,leg])/.028))
            self.lift[leg]=max(self.lift[leg]*p[8],edge*swing)
            knee=np.clip(p[1]*level+p[2]*swing*swing*dh+p[7]*self.lift[leg],-.095,.248)
            lead=p[5]*self.toe[leg]+p[6]*self.lift[leg]
            extra[a]=-.49*knee-lead
            extra[a+3]=knee
            extra[a+4]=-.51*knee-p[0]*grade*(1.-p[9]*self.lift[leg])+lead
            extra[14]+=p[4]*dh
        self.off+=p[3]*(np.clip(extra,-.33,.33)-self.off)
        self.max_delta=max(self.max_delta,float(np.max(abs(self.off))))
        out[:15]+=self.off
        c.actor.base.correct_observer(e,self.off)
        c.tracker.record(e,out)
        return out
