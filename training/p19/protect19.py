"""Shorten steps during balance recovery. Uses proprioceptive innovations only."""
from space19 import *
from stride19 import Controller as Walking
from flow import bound
BASE=np.load(RUN/'strideA/best.npy')
# Trigger threshold, persistence, approach, residual, time constant, duration,
# lateral and longitudinal gain blend and curvature of the speed ramp.
INIT=np.array([.034,.963,.68,.06,.58,.266, .06,.0,.0,.0,.0,.0,.0,.0,.0,.0])
SCALE=np.array([.006,.017,.21,.09,.19,.026, .22,.21,.18,.07,.09,.04,.044,.022,.06,.04])
LO=[.026,.89,.28,0.,.17,.205,-.45,-.35,-.38,-.16,-.22,-.093,-.135,-.05,-.17,-.14]
HI=[.047,.991,.97,.36,.95,.34,.65,.46,.47,.22,.3,.11,.125,.057,.2,.14]
class Controller(Walking):
    def __init__(self,p=None):
        super().__init__(BASE,'stride')
        self.z=np.clip(np.load(RUN/'reflex/best.npy') if p is None else p,LO,HI)
        self.evidence=self.memory=self.risk=self.drive=0.
        self.nominal=self.guard.lo.copy()
        self.normal=self.p.copy()
        self.velocity=self.pace.gait.p[10]
        self.reaction=self.guard.cfg.copy()
        self.guard.cfg=self.reaction.copy()
        self.estimate=np.zeros(2)
    def act(self,e,v=0.,w=0.,cue=0):
        g=self.guard;p=self.z
        q=e.data.qpos;u=e.data.qvel
        self.drive+=(.13 if v or w else .249)*(float(abs(v)+abs(w)>.0001)-self.drive)
        if g.estimate is not None:
            x,y,wx,wy=g.estimate
            residual=math.hypot(u[0]-x,u[1]-y)+.014*math.hypot(u[3]-wx,u[4]-wy)
            self.evidence+=.58*(residual-self.evidence)
            unexpected=bound((self.evidence-p[0])/.012,0.,1.)
            leaning=bound((math.hypot(q[4],q[5])-.071)/.038,0.,1.)
            self.memory=max(self.memory*p[1],unexpected,leaning)
        request=bound(1.65*self.memory,0.,1.)
        self.risk+=p[2]*(request-self.risk)
        h=self.risk
        self.active=self.drive*(1.-h*(1.-p[3]))
        if h>.000001:
            clock=self.pace.base
            clock.period+=h*p[4]*(min(clock.period,p[5])-clock.period)
        self.guard.lo[2:4]=self.nominal[2:4]*(1.+h*p[6])
        self.guard.lo[:2]=self.nominal[:2]*(1.+h*p[7])
        self.guard.lo[12]=self.nominal[12]*(1.+h*p[8])
        self.guard.cfg[3]=self.reaction[3]+p[9]*h
        self.guard.cfg[14]=self.reaction[14]+p[11]*h
        self.guard.cfg[7]=self.reaction[7]+p[10]*h
        self.pace.gait.p[10]=self.velocity*(1.+p[12]*h)
        self.pace.gait.p[10]=max(.81,self.pace.gait.p[10])
        self.p[15]=self.normal[15]+p[13]*h
        self.p[4]=self.normal[4]+p[14]*h
        self.p[6]=self.normal[6]+p[15]*h
        out=self.actor.act(e,v,w,cue)
        self.phase=self.actor.phase
        return out
def scenarios(rng,it,count,valid=False):
    batch=[]
    for i in range(count):
        k=i if valid else (it*3+i*5)%14
        seed=int(rng.integers(4410000,4420000) if valid else rng.integers(4270000,4380000))
        n=int(rng.integers(169,211) if valid else rng.integers(135,161))
        v=float(rng.uniform(.168,.264));w=float(rng.uniform(.17,.275))*(1 if k%2 else -1) if k%3 else 0.
        t=int(rng.integers(52,n-18)) if k%4!=1 else n+25+int(rng.integers(-7,8))
        mu=float(rng.uniform(.394,.806))
        pulses=[(t,float(rng.uniform(4.,8.7 if k!=6 else 10.0)),float(rng.uniform(-180.,180.)))]
        parts=[(n,v,w)]
        if k in (8,10):parts=[(n//2,v,w),(70,0.,0.),(n//2+15,.215,-w)];pulses=[]
        s=motion(seed,parts,pulses,mu,25,95 if valid else 83)
        if k in (2,4,7,8,11,12,13):
            a,b,c=[int(x) for x in rng.permutation(np.arange(1,8))[:3]]
            s['cues']=[[30,94,a],[94,155,b],[155,s['b']+9,c]]
        batch.append(s)
    return batch
