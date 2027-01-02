"""Optional slow pelvis-position servo on top of the transient stopper.
The hip/ankle offsets are opposite to keep the feet level while correcting
the remaining position error. Offsets decay smoothly if movement restarts.
"""
from stopper import Controller as Transient, HOME,selected,clip
import math
import numpy as np
START=np.array([1.15,.65,.45,.055,.038,.067,.32,.077,.040,.012])
SCALE=np.array([.55,.34,.32,.021,.019,.024,.1,.035,.07,.07])
class Controller(Transient):
    def __init__(self,p=None,base=None):
        super().__init__(selected(),base)
        if p is None:
            file=HOME/'trim.npy'
            p=np.load(file) if file.exists() else START
        self.trim=p
        self.adx=self.ady=self.ada=0.
        self.anchor=None
        self.calm=0.
    def act(self,e,v=0.,w=0.):
        o=super().act(e,v,w)
        return self._trim(e,o)
    def _trim(self,e,o):
        if not self.moved:return o
        kx,ky,ka,mx,my,ma,delay,alpha,kdx,kdy=self.trim[:10]
        guarded=len(self.trim)>10
        if not self.idle:self.anchor=None;self.calm=0.
        if self.idle>max(.18,delay):
            q=e.data.qpos;u=e.data.qvel
            a,b,c,d=q[3:7]
            yaw=math.atan2(2*(a*d+b*c),1-2*(c*c+d*d))
            co,si=math.cos(yaw),math.sin(yaw)
            dx,dy=q[0]-self.rx,q[1]-self.ry
            scale=min(1.,max(0.,(self.idle-max(.18,delay))/.24))
            sx=clip(kx*(dx*co+dy*si)+kdx*(u[0]*co+u[1]*si),max(.005,min(.090,mx)))*scale
            sy=clip(ky*(dy*co-dx*si)+kdy*(u[1]*co-u[0]*si),max(.005,min(.078,my)))*scale
            sa=clip(ka*math.sin(yaw-self.theta),max(.005,min(.14,ma)))*scale
            if guarded:
                if self.anchor is None:
                    quiet=math.hypot(*u[:2])<self.trim[10] and math.hypot(*u[3:6])<.46 and math.hypot(b,c)<.032
                    self.calm=self.calm+e.dt if quiet else 0.
                    if self.calm>=.079 and self.idle<self.trim[11]:
                        self.anchor=(sx/scale,sy/scale,sa/scale)
                sx,sy,sa=self.anchor or (0.,0.,0.)
        else:sx=sy=sa=0.
        fade=min(.25,max(.043,alpha)) if self.idle else .167
        self.adx+=fade*(sx-self.adx)
        self.ady+=fade*(sy-self.ady)
        self.ada+=fade*(sa-self.ada)
        for j in (0,6):
            o[j]-=self.adx
            o[j+1]+=self.ady
            o[j+2]+=self.ada
            o[j+4]+=self.adx
            o[j+5]-=self.ady
        return o

class AfterStop(Controller):
    """Apply only the alignment servo to an existing stopper, including combo.

    Call the wrapped controller exactly once per physical tick, using its own
    command reference, timer, and restart logic. No second braking loop runs.
    """
    def __init__(self,stop,p=None):
        super().__init__(p=p,base=stop)
    def act(self,e,v=0.,w=0.):
        stop=self.base
        o=stop.act(e,v,w)
        self.moved=stop.moved
        if not self.moved:return o
        self.rx,self.ry,self.theta,self.idle=stop.rx,stop.ry,stop.theta,stop.idle
        return self._trim(e,o)
