"""Causal motion imitation over a reactive walking controller. Called at 50 Hz."""
from space18 import *
import policy17e,bridge
from flow import bound
# Tracking amplitude, phase rate, blend time, three-pole filter, dist. protection.
# Waist scales, dynamic balance, human walking and turn coupling.
INIT=np.array([.99,1.04,.47,.36,.075, .87,.70,.54, .43,.45,.005,.0,
               .70,.82,.28,.085,.16,.25,.82,.0,.0,.0])
SCALE=np.array([.066,.065,.109,.054,.1,.13,.13,.13,.40,.32,.10,.09,
                .14,.18,.18,.058,.075,.16,.5,.051,.025,.035])
LO=[.77,.82,.30,.205,0., .46,.28,.24, -.85,-.85,-.25,-.26, .32,.46,.11,.039,.018,-.36,-.32,-.19,-.056,-.14]
HI=[1.09,1.21,.88,.55,.45, 1.18,1.14,1.12, 1.65,1.80,.43,.28, 1.09,1.16,.91,.26,.36,.64,1.95,.31,.11,.19]
@lru_cache(maxsize=1)
def skills():
    with np.load(RUN/'fit/human.npz') as d:return {k:d[k] for k in d.files}
@lru_cache(maxsize=1)
def default():
    return np.load(RUN/'chosen.npy')
def ease(t):
    t=min(1.,max(t,0.))
    return t**3*(10.+t*(-15.+6.*t))
class Controller:
    def __init__(self,p=None,mode='actor18'):
        self.mode=mode
        self.base=policy17e.Controller('selected') if mode=='p17e' else bridge.Controller()
        self.phase=-1.19
        if mode=='p17e':return
        p=self.p=np.clip(default() if p is None else p,LO,HI)
        self.gait=skills()['gait']
        self.turn=float(skills()['turn_lead'])
        self.pred=skills()['com']
        self.prims=skills()['decoded']*np.array([p[5],p[6],p[7]]+[p[0]]*14)
        self.fade=self.elapsed=self.amount=self.prevamt=0.
        self.cue=0
        self.blend=np.zeros(17);self.prev=self.blend.copy()
        self.f1=self.blend.copy();self.f2=self.blend.copy();self.f3=self.blend.copy()
        self.last=np.zeros(2)
        self.hold=np.zeros(2)
        self.wave=np.zeros(29)
        self.arm_mask=np.array([0.]*3+[1.]*14)
        self.prepared=[(i,k) for i,k in ((0,15),(6,22))]
    def act(self,e,v=0.,w=0.,cue=0):
        act=self.base.act(e,v,w)
        if self.mode=='p17e':
            self.phase=self.base.impl.pace.base.phase
            return act
        p=self.p;g=self.base;self.phase=g.phase
        if self.mode=='bridge':return act
        if self.cue!=cue:
            self.prev=self.blend.copy();self.prevamt=self.amount
            self.cue=cue;self.elapsed=0.
            # The previous command is retained even if interrupted halfway through.
            self.fade=p[2]*(1.+p[19]*min(1.,np.linalg.norm(self.prev-self.prims[cue,0])*.4))
        age=self.elapsed;self.elapsed+=DT
        s=min(99.,age*p[1]/DT)
        a=int(s)
        goal=self.prims[cue,a]+(s-a)*(self.prims[cue,a+1]-self.prims[cue,a])
        h=1. if self.mode=='cut' or self.fade==0. else ease(self.elapsed/self.fade)
        self.amount=self.prevamt+h*((1. if cue else 0.)-self.prevamt)
        self.blend=self.prev+h*(goal-self.prev)
        alpha=p[3]
        if self.mode=='cut':flow=self.blend
        else:
            self.f1+=alpha*(self.blend-self.f1)
            self.f2+=alpha*(self.f1-self.f2)
            self.f3+=alpha*(self.f2-self.f3)
            flow=self.f3
        self.hold[0]+=alpha*(self.amount-self.hold[0])
        self.hold[1]+=alpha*(self.hold[0]-self.hold[1])
        mask=self.amount if self.mode=='cut' else self.hold[1]
        scale=1.-p[4]*g.stress
        power=g.envelope*(1.-.65*g.stress)*min(1.23,.33+3.08*abs(g.speed))
        # Continuously track the CMU cycle, preserving the feedback planner's clock and foot contacts.
        theta=(self.phase+p[17])*(512/(2.*math.pi))
        i=math.floor(theta)
        cyc=self.gait[i%512]+(theta-i)*(self.gait[(i+1)%512]-self.gait[i%512])
        r=self.wave;r.fill(0.)
        for leg,arm in self.prepared:
            knee=p[15]*cyc[leg+3]*power
            hip=power*p[20]*(cyc[leg]+.5*cyc[leg+3])
            r[leg+3]=knee
            r[leg]=-.49*knee+hip
            r[leg+4]=-.51*knee-hip
            r[arm]=p[12]*power*(cyc[arm]-.115*math.sin(self.phase-.11)*(1. if arm==15 else -1.))
            r[arm+3]=p[13]*power*(cyc[arm+3]-.058*math.sin(self.phase-.57)*(1. if arm==15 else -1.))
        r[12:15]=power*p[14]*cyc[12:15]
        r[12]+=p[18]*g.turn*self.turn
        r[12:]+=scale*(flow-mask*self.arm_mask*(r[12:]+act[12:]))
        # Counter the displacement of upper mass in pelvis coordinates.
        x=flow*scale
        diff=np.sin(x)@self.pred[:17]+(np.cos(x)-1.)@self.pred[17:]
        rate=(diff-self.last)/DT
        self.last=diff
        fx=p[8]*diff[0]+p[10]*rate[0]
        fy=p[9]*diff[1]+p[11]*rate[1]
        r[4]+=fx;r[10]+=fx
        r[5]-=fy;r[11]-=fy
        r[0]+=p[21]*fx;r[6]+=p[21]*fx
        g.correct_observer(e,r[:15])
        return act+r
