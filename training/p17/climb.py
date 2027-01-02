"""Curbed walkway mode. Uses the body and gait phase only, not riser location or height."""
from lab import *
from sweep import Controller as Base
import terrain
DEFAULT=np.r_[terrain.DEFAULT,np.zeros(5),1.12,.04,.0,.0]
SIGMA=np.r_[terrain.SIGMA*.84,[.017,.03,.015,.006,.010],.125,.036,.05,.038]
class Controller(Base):
    def __init__(self,p=None):
        self.all=DEFAULT if p is None else p
        super().__init__(self.all[:23])
        self.boost=0.
    def act(self,e,v,w):
        gain,lift,drag,lean=self.all[-4:]
        # Sense the change in forward speed on loss of progress. Tuck both elbows.
        self.boost+=.16*(max(0.,min(1.,(v*.83-self.vx)/.14)) -self.boost)
        self.gait.base.p[2]=self.all[2]+lift*self.boost
        o=super().act(e,v*gain,w)
        o[4]-=drag*self.boost;o[10]-=drag*self.boost
        o[14]+=lean*self.boost
        o[16]-=.126;o[23]+=.126
        return o
