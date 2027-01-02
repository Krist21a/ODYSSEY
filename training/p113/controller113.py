"""Residual two-step MPC and inverse-dynamics WBC. No pulse, map or future sensor input."""
from core113 import *
from release112 import Controller as Prior
from control.mpc import footplan
from control.wbc import WholeBody

# Capture distance, pressure and dynamic COM task weights. Neutral gait gain,
# inward step gate, transient support, orientation, arm momentum and smoothing.
INIT=np.array([.24,.32, .66,.63, .11,.13, .030,.62, .65, .31, .052,.22, .42,.26,.40,.98])
SCALE=np.array([.19,.25, .58,.59, .26,.23, .044,.38, .36,.25, .10,.37, .22,.21,.27,.28])
LOW=np.array([.035,.04, -.75,-.8, -.49,-.56, .006,.10, .14,.03, -.19,-.70, .15,.01,.07,.46])
HIGH=np.array([.79,.90, 1.9,1.9,.85,.88,.17,1.4,1.65,.89,.34,1.36,.82,.88,1.05,1.65])
@lru_cache(maxsize=1)
def nominal_com():
    with np.load(T13/'reference.npz') as z:return z['coef']

class Servo:
    def __init__(self,p,mode,trace):
        self.p=np.clip(p,LOW,HIGH)
        self.mode=mode;self.wbc=WholeBody();self.nom=nominal_com()
        self.vf=self.wf=self.idle=0.
        self.delta=np.zeros(29);self.target=np.zeros(29)
        self.side=-1;self.step=np.zeros(2);self.plan=np.zeros((3,2))
        self.solves=self.calls=0;self.stepsize=self.largest=0.
        self.log=[] if trace else None
        self.violation=0.;self.quality=0.
    def apply(self,c,e,out,v,w,cue,ph):
        o=c.tracker;age=o.age;g=c.ground
        p=self.p
        self.vf+=.13*(v-self.vf);self.wf+=.13*(w-self.wf)
        self.idle=min(1.,self.idle+.05) if abs(v)+abs(w)<.001 else 0.
        t=age*DT
        hit=0<age<=82
        amp=0.
        if hit:
            amp=min(1.,math.hypot(o.jx,o.jy)/.17)*math.exp(-max(0.,t-.21)/(.43*p[15]))*min(1.,max(0.,1.63-t)/.28)
        moving=c.pace.base.a
        # Use swing phase to predict support change, with groundedness inferred
        # independently from the two FK sole heights and from elapsed time.
        sn,cs=math.sin(ph),math.cos(ph)
        side=0 if cs>=0. else 1
        changed=side!=self.side
        go=(amp>1.e-5 or moving>.05) and c.clock>17
        if go and (hit and age<26 or changed or c.clock%3==0):
            q=e.data.qpos;u=e.data.qvel;foot=g.points.mean(axis=1)
            M=self.wbc
            O,com,vel=M.state(e)
            xy=c.guard.root.base
            ref=feature(ph,v,w,self.vf,self.wf,self.idle)@self.nom
            trail=(com-np.array([xy.rx,xy.ry]))@O+np.array([v*DT,0.])-ref[:2]
            stance=1-side
            relative=(com-foot[stance,:2])@O-ref[4+2*stance:6+2*stance]
            err=vel@O-ref[2:4]
            T=max(.235,min(.62,c.timing[0]));omega=math.sqrt(9.81/max(.47,min(.84,M.d.subtree_com[1,2]-foot[stance,2])))
            remaining=max(.036,T*(.5-math.atan2(sn if side==0 else -sn,abs(cs))/math.pi)-.024)
            # One model-prediction innovation per tick, fading after the first five samples.
            impulse=(np.array([o.jx,o.jy])@O)*max(0.,1.-age*.19) if hit else 0.
            xi=.24*trail+.76*relative+(err+p[13]*impulse)/omega
            xi=np.clip(xi,-.149,.149)
            if self.mode=='no_mpc':
                self.plan[:]=np.array([np.clip(xi,-.02,.02),xi,xi*.5])
            else:
                hist=None if changed or self.side<0 else self.plan[1]
                self.plan,resid=footplan(xi,remaining,T,omega,side,p[8],hist)
                self.solves+=1
            self.side=side;dp=self.plan[1];self.stepsize+=math.hypot(*dp)
            # Activation is based on measured instability. The same model also
            # runs at low gain while undisturbed, including transfers between gestures.
            pitch=2.*(q[3]*q[5]-q[4]*q[6]);roll=2.*(q[3]*q[4]+q[5]*q[6])
            tilt=np.array([roll+.054*u[3],pitch+.054*u[4]])
            risk=min(1.,max(0.,(math.hypot(*tilt)-.092)*8.5))
            envelope=(amp+(1.-amp)*(p[6]*min(1.,moving*2.)+p[9]*risk))
            if g.rough and not g.slope:envelope*=.26
            landing=dp*p[:2]
            if (side==0 and dp[1]<0.) or (side==1 and dp[1]>0.):landing[1]*=p[7]
            sweep=min(1.,.16+1.28*abs(cs))*max(.22,min(1.,moving*1.9))
            self.step=landing*envelope*sweep
            pressure=self.plan[0]*p[2:4]*envelope
            drift=-xi*p[4:6]*envelope
            upright=-p[10]*tilt*envelope
            herr=-p[11]*c.err12[:2]*amp
            if self.mode=='no_wbc':
                # Simpler fixed leg mapping, same planner, no mass, Jacobian or support solve.
                self.target.fill(0.);a=6*side;b=6*stance
                self.target[a]=-1.55*self.step[0];self.target[a+1]=1.55*self.step[1]
                self.target[a+4:a+6]=-self.target[a:a+2]
                self.target[b+4]=pressure[0]*.64;self.target[b+5]=-pressure[1]*.64
            else:
                self.target=M.solve(foot,O,side,self.step,pressure,drift,upright,herr,cue,self.log is not None)
                self.calls+=1
        if not go:
            self.target.fill(0.);self.side=-1;self.step.fill(0.);self.plan.fill(0.)
        beta=p[12] if hit else min(p[12],.23)
        self.delta+=beta*(self.target-self.delta)
        if self.largest or go:
            self.largest=max(self.largest,float(np.max(abs(self.delta))))
            c.actor.base.correct_observer(e,self.delta[:15])
            out+=self.delta;c.tracker.record(e,out)
        if self.log is not None:self.log.append((self.side,self.step.copy(),self.plan.copy(),self.delta.copy(),self.wbc.err))
        return out

class Controller(Prior):
    def __init__(self,p=None,mode='p113',flow=False,trace=False):
        super().__init__(mode='causal' if mode=='causal' else 'p112')
        self.servo=Servo(INIT if p is None else p,mode,trace)
        if flow and mode!='old_flow':
            from blend13.flow import install
            install(self)
        self.map=None
    def act(self,e,v=0.,w=0.,cue=0):
        ph=self.phase
        out=super().act(e,v,w,cue)
        out=self.servo.apply(self,e,out,v,w,cue,ph)
        if self.map is not None:out=self.map.apply(self,e,out,v,w,cue)
        return out
