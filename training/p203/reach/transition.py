"""Continuity fix for the lift-to-door target on the exact transition frame.

Import after motor202 has initialized the original controller bindings.
"""
import numpy as np
from fusion import Early,slow

class ContinuousEarly(Early):
    def act(self,u):
        if self.phase!='lift':return super().act(u)
        goal=self.trajectory()
        end=self.kin.solve(self.d.qpos,self.ik,goal[:3],goal[3],5)
        self.ik=end
        # trajectory() may already have reset age for door, but this is still
        # the terminal control sample of the lift. Do not return to prepared.
        s=1. if self.phase!='lift' else slow(self.age/self.seconds)
        desired=self.prepared+s*(end-self.prepared)
        step=np.clip(desired-self.q,-.047,.047)
        self.q+=step
        u[22:29]=self.q+.48*self.damp*step/.020+self.d.qfrc_bias[28:35]/self.kp*.8
        u[15]+=.074+.019*s;u[18]-=.114+.064*s
        return u
