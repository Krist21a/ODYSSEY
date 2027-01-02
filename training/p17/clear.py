"""Second terrain candidate. Broaden the knee lift and let the swing toe rise before mid-swing."""
import math
import numpy as np
import terrain
DEFAULT=np.r_[.212,.486,.44,1.02,.199,-.004,.0,.0,.014,.084,.006,.005,.94,.93,.003,.0,.0,.0,
              .084,.011,.038,.04,.03]
SIGMA=np.r_[terrain.SIGMA*.83,.065,.046,.036,.044,.021]

class Controller(terrain.Controller):
    def __init__(self,p=None):
        self.shape=DEFAULT if p is None else p
        super().__init__(self.shape[:18])
        self.past=[(0.,0.),(0.,0.)]
    def act(self,e,v=0.,w=0.):
        o=super().act(e,v,w)
        ph=self.gait.base.phase
        a=self.gait.base.a
        lift,pitch,hip,roll,push=self.shape[18:]
        for j,(idx,side) in enumerate(((0,1.),(6,-1.))):
            x=side*math.sin(ph);c=side*math.cos(ph)
            arc=max(0.,1-c*c)*max(0.,c)*a
            k=lift*3.0*arc
            f=hip*x*max(0.,c)*a+.5*k
            oldk,oldf=self.past[j];self.past[j]=(k,f)
            o[idx]-=f+3.6*(f-oldf)
            o[idx+3]+=k+1.1*(k-oldk)
            o[idx+4]+=f-k+pitch*max(c,0.)*x*a-push*a
            o[idx+1]+=side*roll*arc
        return o
