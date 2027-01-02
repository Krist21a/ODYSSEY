"""Pitch compensation for a foot loading toe-first onto a raised surface."""
from lab import *
from climb import Controller as Base
from reflex import sat
DEFAULT=np.array([.58,.38,.065,.020,.45,.0,.08,.04, .0,.0,.0,.00, .0,.0])
SIGMA=np.array([.32,.22,.027,.016,.24,.17,.32,.34,.07,.055,.053,.060,.026,.010])
class Controller(Base):
    def __init__(self,p=None):
        self.control=DEFAULT if p is None else p
        base=params('curb').copy()
        base[23]+=self.control[8];base[2]+=self.control[9]
        base[9]+=self.control[12];base[0]+=self.control[13]
        super().__init__(base)
        self.floor=[0.,0.];self.bias=0.;self.lastx=0.
    def act(self,e,v=0.,w=0.):
        o=super().act(e,v,w)
        q=e.data.qpos
        pitch=2*(q[3]*q[5]-q[4]*q[6])
        phase=self.gait.base.phase
        factor=max(0.,min(1.,self.gait.base.a*1.5))
        fwd,local,thr,b,lag,hip,knee,trunk,speed,H,cp,move,_,_=self.control
        for j,(k,r) in enumerate(((7,1.),(13,-1.))):
            stance=math.cos(phase)*r<-.15
            slope=-(pitch+q[k]+q[k+3]+q[k+4])
            self.floor[j]+= (.43 if stance else .08)*((max(0.,min(.24,slope-thr)) if stance else 0.)-self.floor[j])
        target=max(max(self.floor),max(0.,min(.23,-pitch-b)))
        self.bias+=min(.85,max(.10,lag))*(target-self.bias)
        for j,(k,r) in enumerate(((0,1.),(6,-1.))):
            swing=max(0.,r*math.cos(phase))
            dz=self.bias*knee*swing*swing
            offset=cp*swing*self.bias
            o[k]+=factor*(-hip*self.bias-.49*dz-offset)
            o[k+3]+=factor*dz
            o[k+4]+=factor*(-fwd*self.bias-local*self.floor[j]-.51*dz+offset)
            o[k+1]+=move*r*factor*self.bias
        o[14]+=trunk*factor*self.bias
        return o
