"""Command-conditioned residual for curvature, lift distribution and angular calibration."""
import numpy as np
from cadence import Controller as Gait
from pathlib import Path
import math
GAIT=np.load(Path(__file__).resolve().parent/'run/stride/best.npy')
DEFAULT=np.array([.34,.08,1.30,-.26,-.012,.016,0.,.0,.0,.02,1.,-.012])
SIGMA=np.array([.12,.075,.17,.15,.031,.035,.018,.017,.024,.034,.08,.012])
class Controller:
    def __init__(self,params=None):
        self.p=DEFAULT if params is None else params
        self.base=Gait(GAIT.copy())
        self.u=0.;self.delta=0.
    def act(self,e,v=0.,w=0.):
        gain,dgain,rot,drot,side,dside,tilt,ank,ext,lean,forward,drift=self.p
        self.u+=.14*(min(1.,abs(v)/.18)-self.u)
        act=self.u;T=GAIT[0]
        self.base.p[20]=GAIT[20]+side+dside*act
        out=self.base.act(e,v*forward+drift*min(abs(w)/.35,1.)*(1-act),w*(rot+drot*act))
        mag=self.base.w
        u=(gain+dgain*act)*math.sin(self.base.phase)*mag*T*.5/.61
        f=u+.063*(u-self.delta)/e.dt
        self.delta=u
        for i,s in [(0,1.),(6,-1.)]:
            out[i+1]+=s*f
            out[i+5]+=-s*u+ank*mag
            out[i+3]+=s*ext*mag
            out[i]+=tilt*abs(mag)
        out[13]+=lean*mag
        return out
