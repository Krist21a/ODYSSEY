"""Online minimum-roughness upper-body plans for the 50 Hz G1 actor.
The sole preview input is the next announced gesture ID and its user-clock delay.
"""
import numpy as np
from functools import lru_cache
from motion.transition import Transition, DT, HORIZON

# center, duration, D2 penalty, D3 penalty, phase delay, amplitude, phase rate.
DEFAULT=(13.6,25.,230.,2100.,2.9,1.025,1.)
SIZE=128
T=np.arange(SIZE,dtype=float)
@lru_cache(maxsize=16)
def coefficients(a,b):
    # Hold the last three executed offsets fixed. Factor the least-squares
    # system at controller setup, not on the switch or from future plant state.
    M=np.eye(SIZE+3)
    D2=np.diff(M,n=2,axis=0)[1:]
    D3=np.diff(M,n=3,axis=0)
    Q=a*(D2.T@D2)+b*(D3.T@D3)
    return np.linalg.solve(np.eye(SIZE)+Q[3:,3:],np.column_stack((np.eye(SIZE),-Q[3:,:3])))

class Flow(Transition):
    def __init__(self,actor,p=None):
        super().__init__(actor,DEFAULT if p is None else p)
        self.K=coefficients(*self.config[2:4])
        self.history=np.zeros((3,18))
        self.program=np.zeros((SIZE,18))
        self.index=SIZE-1
        self.key=0
        self.last_diff=np.zeros(2)
        self.active=False

    def prepare(self,choice,lead):
        center,width,_,_,delay,gain,rate=self.config
        k=T-lead
        idx=np.clip((k-delay)*rate,0.,99.)
        ix=idx.astype(int)
        a=self.source
        table=a.prims[choice]
        target=np.empty((SIZE+3,18))
        y=target[:SIZE]
        y[:,:17]=table[ix]+(idx-ix)[:,None]*(table[ix+1]-table[ix])
        y[:,3:17]*=gain
        y[:,17]=float(bool(choice))
        x=np.clip((k-center+.5)/width+.5,0.,1.)[:,None]
        h=x*x*x*(10.+x*(-15.+6.*x))
        delta=np.clip(self.history[-1]-self.history[-2],-.06,.06)
        anchor=self.history[-1]+(T+1.)[:,None]*np.exp(-T[:,None]/6.5)*delta
        y[:]=anchor+h*(y-anchor)
        target[SIZE:]=self.history
        self.program[:]=self.K@target
        self.key=choice
        self.index=0
        self.events+=1
        self.starts+=int(lead>0)
        self.active=True

    def act(self,e,v=0.,w=0.,cue=0):
        choice=cue;lead=0
        if self.notice is not None:
            target,ticks=self.notice
            self.notice=(target,ticks-1) if ticks>1 else None
            if target!=cue:choice=target;lead=ticks
        if choice!=self.key:self.prepare(choice,lead)
        a=self.source
        out=a.act(e,v,w,0)
        self.phase=a.phase
        if not self.active:return out
        state=self.program[self.index]
        self.history[:2]=self.history[1:]
        self.history[-1]=state
        self.index=min(SIZE-1,self.index+1)
        # Same arm/gait competition and upper-mass observer correction as actor18.
        p=a.p;g=self.base
        scale=1.-p[4]*g.stress
        x=state[:17]*scale
        out[15:]*=1.-scale*min(1.,max(0.,state[17]))
        out[12:]+=x
        diff=np.sin(x)@a.pred[:17]+(np.cos(x)-1.)@a.pred[17:]
        rate=(diff-self.last_diff)/DT
        self.last_diff=diff
        fx=p[8]*diff[0]+p[10]*rate[0]
        fy=p[9]*diff[1]+p[11]*rate[1]
        more=np.zeros(15)
        more[4]=more[10]=fx
        more[5]=more[11]=-fy
        more[0]=more[6]=p[21]*fx
        more[12:]=x[:3]
        out[:12]+=more[:12]
        g.correct_observer(e,more)
        return out

def install(c,p=None):
    """Wrap an initialized release112.Controller once. A fresh instance per episode."""
    c.actor=Flow(getattr(c.actor,'source',c.actor),p)
    return c
