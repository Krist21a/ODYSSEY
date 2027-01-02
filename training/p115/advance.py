"""Speed-aware residual tracker and protected transition, exploratory development branch."""
if __package__:
    from . import walk
    from .pace import Extended
else:
    import walk
    from pace import Extended
import numpy as np,math
ORIGIN=np.r_[walk.params(),.465,.64,.009,.14,.12,.22,.003,.055]
# Faster command limit, nominal period slope, gate innovation amplitude, low-noise clock penalty, yaw correction, lateral and phase-locked toe release, lift
ITSCALE=np.r_[walk.SCALE115*.6,.036,.18,.006,.16,.28,.24,.007,.035]
LO=np.r_[walk.LO115,.394,.26,.0,.012,-.23,-.42,-.018,-.014]
HI=np.r_[walk.HI115,.59,1.28,.037,.49,1.06,.75,.028,.14]
def final():
    with np.load(walk.D115/'run/advance_winner.npz') as z:return z['params']
class Controller(Extended):
    def __init__(self,p=None):
        self.up=np.clip(final() if p is None else p,LO,HI)
        super().__init__(self.up)
        self.t0=self.z[0];self.h0=self.p[3]
        self.fx115=0.
    def act(self,e,v=0.,w=0.,cue=0):
        a,b,c,d=e.data.qpos[3:7];yaw=math.atan2(2*(a*d+b*c),1-2*(c*c+d*d))
        sp=min(1.,max(0.,(self.cmd115-.21)/.172))
        safe=min(1.,max(0.,(.105-math.hypot(b,c))/.046))
        if 0<self.tracker.age<=60:safe=0.
        self.fx115+=(.10 if safe>self.fx115 else .44)*(safe-self.fx115)
        h=self.fx115
        self.z[0]=self.t0+h*self.up[17]*(.45+.55*sp)
        self.p[3]=self.h0+h*(self.up[18]-self.h0)
        self.pace.limit115=.393+max(0.,self.up[15]-.393)*h*min(1.,max(0.,(self.cmd115-.292)/.169))
        self.pace.tempo115=.6+h*(self.up[16]-.6)
        g=self.guard.root.base
        if g.theta is not None:
            angle=math.remainder(g.theta-yaw,2*math.pi)
            self.pace.omega115=h*np.clip(self.up[19]*angle+self.up[20]*(g.ry-e.data.qpos[1])*math.cos(yaw)-self.up[20]*(g.rx-e.data.qpos[0])*math.sin(yaw),-.106,.106)
        out=super().act(e,v,w,cue)
        if self.fade115>1.e-5:
            # Soft release concentrated near swing onset, knee without changing nominal ankle attitude.
            delta=np.zeros(29)
            for j,k in [(0,1.),(6,-1.)]:
                lift=self.fade115*h*max(0.,k*math.cos(self.phase+.33))**2
                flex=self.up[22]*lift
                delta[j]=-.49*flex
                delta[j+3]=flex
                delta[j+4]=-.51*flex+self.up[21]*lift
            out+=delta;self.actor.base.correct_observer(e,delta[:15]);self.tracker.record(e,out)
        return out
