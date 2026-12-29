"""Adaptive capture with a learned leading-foot placement and ankle/hip response."""
import numpy as np
import recover

DEFAULT=np.r_[recover.DEFAULT,np.zeros(7)]
SIGMA=np.r_[recover.SIGMA*np.array([.91,.67,.71,.78,.8,.64,.9,.77,.88]),[.026,.022,.019,.023,.020,.017,.016]]
class Controller(recover.Controller):
    def __init__(self,params=None):
        v=DEFAULT if params is None else params
        super().__init__(v[:9])
        self.weights=v[9:]
    def act(self,env,v=0.,w=0.):
        out=super().act(env)
        if self.elapsed==1:
            # The leading target is still at zero progression at the trigger.
            ax,ay=self.capture
            side=abs(ay)/max(.012,np.hypot(ax,ay))
            sign=1 if ay>0. else -1
            length,width,late,lean,front,far,when=self.weights
            if self.fast:
                self.target[0]-=far
                self.p[1]+=when
            if ax<0:
                self.target[0]-=length*side
            else:
                self.target[0]+=front*side
            self.target[1]+=sign*width*side
            if side>.68:
                self.p[1]+=late
                self.p[2]+=lean
        return out
