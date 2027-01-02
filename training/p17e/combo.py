"""Co-tune the walking and stopping loops. Same mode for every task, no contextual selection."""
from sim17e import *
import flow,stopper
from functools import lru_cache
from reflex import sat
from flow import bound
# Start from a checkpoint selected for smooth gait in the first development panel.
EARLY=np.load(RUN/'dev/first/flow.npy')
STOP=np.load(HERE/'work_stop/stage1/best.npy')
INIT=np.r_[EARLY, .14,.00, .00, .0, .0, .0,.0, .0,.0, .0,.0, .0]
INIT[0]=.394;INIT[1]=.303;INIT[6]=.977;INIT[8]=1.11
SCALE=np.r_[flow.SCALE*.53,.126,.47,.18,.033,.085,.10,.089,.095,.139,.035,.038,.056]
SCALE[0]=.020;SCALE[1]=.032;SCALE[20]=.023
@lru_cache(maxsize=1)
def default():return np.load(RUN/'combo/best.npy')
class Pace(flow.Controller):
    def __init__(self,z):
        p=z[:24].copy()
        p[0]=bound(p[0],.346,.475);p[1]=bound(p[1],.195,.328)
        self.z=z
        super().__init__(p)
        self.home=p.copy()
        self.hold=0.
        self.anticip=0.
    def act(self,e,v,w):
        z=self.z
        if self.th is not None:
            q=e.data.qpos
            err=(self.ry-q[1])*math.cos(self.th)-(self.rx-q[0])*math.sin(self.th)
            self.anticip+=.23*(err-self.anticip)
        # Keep the desired heading tied to the operator command even while correcting foot placement.
        theta=self.th
        if theta is not None:self.th+=sat(z[24]*w+z[25]*self.anticip,.15)
        self.pf[0]=self.home[0]+z[27]*bound((self.vcmd-.21)/.09,0.,1.)-max(0.,z[28])*self.stress
        self.pf[20]=self.home[20]
        self.base.p[6]=self.home[20]+.25*z[26]*bound((self.vcmd-.20)/.13,0.,1.)
        if theta is not None:rx=self.rx;ry=self.ry
        out=super().act(e,v,w)
        if theta is not None:
            self.th=theta+w*e.dt
            self.rx=rx+v*e.dt*math.cos(theta+.5*w*e.dt)
            self.ry=ry+v*e.dt*math.sin(theta+.5*w*e.dt)
        return out
class Controller(stopper.Controller):
    def __init__(self,p=None):
        z=p if p is not None else default()
        gains=STOP.copy()
        gains[[0,1,2,6,7,12,14]]+=z[29:36]
        super().__init__(gains,Pace(z))
    def act(self,e,v=0.,w=0.):
        correction=abs(v)+abs(w)<.0001 and self.moved
        if correction:
            # A recovery step must not move the command reference on a future restart.
            xy=(self.base.rx,self.base.ry,self.base.th)
        out=super().act(e,v,w)
        if correction:self.base.rx,self.base.ry,self.base.th=xy
        return out

def cases(rng,it,count,valid=False):
    batch=[]
    for j in range(count):
        k=j if valid else (it*3+j*4)%13
        seed=int(rng.integers(1392000,1399999) if valid else rng.integers(1351000,1391000))
        v=float(rng.uniform(.168,.253));w=(.220 if k%2 else -.243) if k in (1,2,4,5,8,10,11,12) else 0.
        n=int(rng.integers(157,211) if valid else rng.integers(111,160))
        parts=[(n,v,w)]
        pulses=[]
        if k in (3,4,10):
            parts=[(n//2,.17,w*.36),(n-n//2,float(rng.uniform(.27,.336)),w*.53)]
        if k in (5,6,11):
            pulses=[(int(rng.integers(45,88)),float(rng.uniform(4.3,8.4)),float(rng.uniform(-180.,180.)))]
        if k in (7,8,9,12):
            az=float(rng.uniform(-180.,180.)) if k%2 else float(rng.uniform(-35,35))+w*n*DT*57.3
            pulses=[(25+n+int(rng.integers(-6,9)),float(rng.uniform(3.5,7.9)),az)]
        batch.append(motion(seed,parts,pulses,float(rng.uniform(.40,.79)),25,90 if valid else 76))
    return batch
def objective(r):
    t,s,n,ref=r.t,r.s,r.n,r.ref
    b=min(n,s['b']);end=t[-1]
    m=math.hypot(end[0]-ref[-1,0],end[1]-ref[-1,1]);yaw=abs(end[3]-ref[-1,2])
    if b<45:return -6.+n/100.,m
    walk=t[38:b]
    tilt=float(np.sqrt(np.mean(walk[:,4]**2)))
    hold=bool(not r.fall and r.ct[-11:].all() and t[-11:,4].max()<=.0872 and t[-11:,8].max()<=.5 and t[-11:,10].mean()<=.08)
    err=float(np.linalg.norm(walk[:,:2]-ref[38:b,:2],axis=1).mean())
    stance=r.q[38:b,7:][:,[3,9]][r.ct[38:b]]
    knee=float(stance.mean()) if len(stance) else 1.
    jerk=np.sqrt(np.mean(np.diff(r.u[37:b,6:],axis=0)**2))/DT
    impacts=np.maximum(r.low[36:b].max(axis=0),0.)
    land=np.count_nonzero(r.ct[39:b]&~r.ct[38:b-1])
    cadence=land*60./(len(walk)*DT)
    smooth=(.68*np.minimum(1.,impacts/.016).mean()-.045*jerk-2.85*max(0.,knee-.242)
            -.010*max(0.,cadence-153)-5.5*tilt-17*np.std(walk[:,2])-.52*walk[:,8].mean()-1.2*t[:,9].sum())
    task=(2.5*n/s['n']+1.35*(not r.fall)+1.55*hold+1.2*math.exp(-err/.085)+1.65*math.exp(-yaw/.116)
          +1.65*math.exp(-m/.025)+1.70*math.exp(-m/.082)+.90*(hold and m<=.05 and yaw<=.15))
    return task+smooth,m
