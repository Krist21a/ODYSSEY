"""P1.11. No trajectory previews at inference. A momentum observer runs one nominal
physical tick and an ensemble scores all ten motion options in one network pass.
"""
from signals111 import *
from flow import bound
from reflex import sat
@lru_cache(maxsize=1)
def policy():
    with np.load(R/'student.npz',allow_pickle=False) as z:
        return z['center'],z['scale'],tuple(z['p'+str(i)] for i in range(6))
def select(x,weights):
    center,scale,(a,b,c,d,f,g)=weights
    x=np.clip((x-center)/scale,-4.,4.)
    h=np.tanh((x@a)+b)
    v=np.tanh((h[:,None,:]@c)[:,0,:]+d)
    z=(v[:,None,:]@f)[:,0,:]+g
    return z.mean(axis=0)

# Timing and amplitude, protected arm counter-rotation, elbow, waist, ankle,
# transfer rate, lateral stepping, brake reflex, balance-cue mixture, costs.
INIT=np.array([.22,.20,.15,.11,.23, .19,.058,.066, .033,.056, .03,.00, .00,.0,.0,.0, .13,.0,.0,.0])
SCALE=np.array([.045,.045,.075,.085,.095, .105,.055,.038, .034,.042,.052,.063, .105,.11,.14,.12, .095,.092,.088,.075])
LO=np.array([.145,.11,.08,-.16,.055, -.19,-.09,-.028, -.063,-.096,-.114,-.127, -.26,-.22,-.33,-.32,.04,-.24,-.22,-.16])
HI=np.array([.32,.34,.36,.34,.50, .48,.19,.175, .10,.14,.148,.136,.31,.33,.33,.30,.52,.25,.28,.23])
class Controller(Teacher):
    def __init__(self,p=None):
        super().__init__()
        self.params=np.clip(INIT if p is None else p,LO,HI)
        self.net=policy()
        self.enabled=True;self.arms=True;self.legs=True;self.waist=True
        self.trace=[];self.response=0.;self.rejoins=0
        self.bias=np.zeros(17)
    def preview(self,*args,**kw):
        raise AssertionError('P1.11 has no online trajectory search')
    def choose(self,e,v,w,cue,age):
        start=time.perf_counter_ns()
        score=select(sense(self,e,v,w,cue,age),self.net)
        k=int(np.argmax(score))
        self.selected=k
        self.decisions.append([self.clock,age,k,score.tolist()])
        self.plan_ms.append((time.perf_counter_ns()-start)*1e-6)
    def act(self,e,v=0.,w=0.,cue=0):
        out=super().act(e,v,w,cue)
        o=self.tracker;age=o.age
        self.response=0.
        if not self.enabled or age<1 or age>71:
            return out
        p=self.params
        q=e.data.qpos;u=e.data.qvel
        a,b,c,d=q[3:7]
        co=1-2*(c*c+d*d);si=2*(a*d+b*c)
        jx=o.jx*co+o.jy*si;jy=o.jy*co-o.jx*si
        force=bound(math.hypot(jx,jy)/.275,0.,1.24)
        x=sat(jx/.285,1.12);y=sat(jy/.285,1.12)
        t=age*DT
        # Rise and return with continuous velocity, always advancing the original gesture clock.
        h=min(1.,t/p[0]);k=h*h*(3.-2.*h)
        decay=math.exp(-.5*(max(0.,t-p[0])/p[1])**2)*bound((1.32-t)/.23,0.,1.)
        pulse=k*decay
        lead=math.sin(math.pi*h)*decay
        self.response=pulse*force
        delta=np.zeros(29)
        if self.arms:
            # The gesturing arm receives less added excursion. Opposite shoulder
            # remains available even when reaching with one hand.
            for i,sgn,codes in ((15,1.,(2,4)),(22,-1.,(1,3))):
                busy=1. if cue in codes else .60 if cue in (5,7) else .20 if cue==6 else 0.
                envelope=pulse*(1.-p[16]*busy)
                extra=p[2]*force+sgn*p[3]*y
                delta[i]=envelope*(-p[4]*x+p[6]*force)+.045*sgn*y*lead
                delta[i+1]=sgn*envelope*max(.012*force,extra)
                delta[i+2]=envelope*p[7]*y
                delta[i+3]=-envelope*(p[5]*force+.08*abs(x))
        if self.waist:
            delta[13]=-pulse*p[8]*y
            delta[14]=pulse*p[9]*x
            delta[12]=pulse*p[10]*y*math.sin(self.phase)
        if self.legs:
            flex=bound((1.1-t)*2.,0.,1.)
            late=math.exp(-max(0.,t-.075)/.153)*min(1.,t/.08)*flex
            brake=float(abs(v)+abs(w)<.001)
            roll=-2.*(a*b+c*d)-.042*u[3]
            r=late*sat(roll-sat(roll,.040),.135)
            for i,sgn in ((0,1.),(6,-1.)):
                up=max(0.,sgn*math.cos(self.phase))
                bend=sgn*((p[12]+brake*p[13])*y*late+p[14]*r)+p[15]*brake*up*up*late*force
                span=(p[17]+brake*p[18])*y*up*late
                delta[i]-=.49*bend;delta[i+3]+=bend
                delta[i+1]+=span;delta[i+5]-=span+p[11]*y*late
                delta[i+4]+=-.51*bend+brake*p[19]*x*late
        self.actor.base.correct_observer(e,delta[:15])
        out+=delta
        self.tracker.record(e,out)
        return out

class Plain(Controller):
    def __init__(self,p=None):
        super().__init__(p)
        self.enabled=False
class NoArm(Controller):
    def __init__(self,p=None):
        super().__init__(p)
        self.arms=False
