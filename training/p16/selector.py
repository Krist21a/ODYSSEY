"""A direction selector using only state, with two learned capture-step policies."""
from pathlib import Path
import numpy as np
from brace import Controller as Split
from functools import lru_cache

@lru_cache(maxsize=2)
def learned(folder):
    return np.load(Path(__file__).resolve().parent/'run'/folder/'best.npy')

DEFAULT=np.array([.109,.272,.019, .0,0., 0.,0., 0.,0., 0.,0., .0,
                 .026,.012, .032,.02,.064,.038,.03,.02,.0,.0])
SIGMA=np.array([.021,.034,.014,.045,.050,.030,.040,.027,.045,.023,.013,.025,
                .044,.024,.047,.036,.055,.039,.036,.032,.035,.025])

class Controller:
    def __init__(self,params=None):
        self.params=DEFAULT if params is None else params
        self.i=0
        self.branch=None
        self.past=0.
    def act(self,e,v=0.,w=0.):
        self.i+=1
        if self.branch is not None:
            return self.branch.act(e)
        vx,vy=e.data.qvel[:2]
        ax=vx-self.past
        self.past=vx
        (neg,pos,thr,bscale,fscale,by,fy,bb,fb,by2,fy2,h,
         hard,delay,spread,reach,fan,side,angle,jink,follow,lean)=self.params
        if self.i<10 or not ((vx<-max(.086,neg) and ax < -max(.007,thr)) or
                             (vx>max(.266,pos) and ax>max(.007,thr))):
            return np.zeros(29)
        rear=vx<0.
        p=learned('step1' if rear else 'reach').copy()
        p[0]+=bscale if rear else fscale
        p[18]+=by if rear else fy
        p[27]+=bb if rear else fb
        p[23]+=by2 if rear else fy2
        p[2]+=h
        ratio=min(1.,abs(vy/vx)*.83)
        if rear:
            speed=min(1.,max(0.,(abs(ax)-.073)/.033))
            p[0]+=hard*speed
            p[1]+=delay*speed
            p[17]+=spread*ratio
            p[27]+=reach*ratio
            p[22]+=follow*speed
            p[23]+=lean*speed
        else:
            p[17]+=fan*ratio
            p[23]+=side*ratio
            p[0]+=angle*ratio
            p[27]+=jink*ratio
        self.branch=Split(p)
        self.branch.i=self.i
        return self.branch.act(e)
