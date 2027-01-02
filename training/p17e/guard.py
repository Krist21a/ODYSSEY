"""A learned one-step velocity observer gates a fast, transient change in walking strategy."""
from sim17e import *
import combo, stoptrim
from functools import lru_cache
from flow import bound
from reflex import sat
NOMINAL=np.load(RUN/'combo/best.npy')
FAST=np.load(RUN/'flow/best.npy')
PREDICT=np.load(RUN/'observer/weights.npy')
# Innovation threshold, time constants, period, balance amplitude, gain blending,
# catch placement, swing height, torso and ankle compensation, recovery yaw.
INIT=np.array([.018,.29,.958,.235,.78,.64,.80,.54, .02,.05,.62,.15,
               .94,.42,.140,.072,.12,.0, .0,.0,.0,.0])
SCALE=np.array([.005,.14,.021,.035,.34,.34,.38,.31,.04,.048,.33,.35,
                .54,.31,.046,.022,.066,.079,.074,.13,.12,.054])
@lru_cache(maxsize=1)
def default():
    return np.load(RUN/'guard/best.npy')
class Controller:
    def __init__(self,p=None,trim=True,raw=False,observe=True):
        self.cfg=default() if p is None else p
        stop=combo.Controller(NOMINAL.copy())
        self.pace=stop.base
        self.root=self.pace if raw else stoptrim.AfterStop(stop) if trim else stop
        self.estimate=None
        self.signal=self.resid=self.gate=self.latent=0.
        self.features=np.ones(54)
        self.lo=self.pace.p.copy()
        self.observe=observe
        self.phase_speed=self.forward=self.side=0.
    def act(self,e,v=0.,w=0.):
        z=self.cfg;q=e.data.qpos;u=e.data.qvel
        a,b,c,d=q[3:7];co=1-2*(c*c+d*d);si=2*(a*d+b*c)
        pitch=2*(a*c-b*d);roll=2*(a*b+c*d)
        if self.estimate is not None:
            x,y,wx,wy=self.estimate
            ex=u[0]-x;ey=u[1]-y
            self.resid=math.hypot(ex,ey)
            innov=self.resid+.017*math.hypot(u[3]-wx,u[4]-wy)
            self.signal+=.53*(innov-self.signal)
            cue=bound((self.signal-bound(z[0],.010,.031))/.016,0.,1.) if self.observe else 0.
            tilt=bound((math.hypot(pitch,roll)-bound(z[15],.061,.151))/.069,0.,1.)
            self.latent=max(self.latent*bound(z[2],.876,.986),cue,tilt)
            self.gate+=bound(z[1],.085,.72)*(self.latent-self.gate)
        h=self.gate
        g=self.pace
        # Blend continuous coefficients, without resetting the phase or the estimator.
        base=NOMINAL
        g.home[0]=base[0]+h*(bound(z[3],.193,.296)-base[0])
        g.home[20]=base[20]+h*(FAST[20]-base[20])*z[5]
        g.pf[1]=base[1]+h*z[8]
        g.pf[2]=base[2]+h*z[9]
        g.pf[3]=base[3]+h*(FAST[3]-base[3])*z[7]
        g.pf[6]=base[6]+h*z[17]
        g.pf[8]=base[8]+h*z[12]
        g.pf[9]=base[9]+h*z[13]
        g.pf[23]=base[23]+h*z[16]
        g.p[0:4]=self.lo[:4]*(1.+h*z[18])
        g.p[2:4]*=1.+h*z[11]
        g.p[8]=self.lo[8]+h*(z[14]-self.lo[8])
        g.p[10]=self.lo[10]+h*z[19]
        g.p[11]=self.lo[11]+h*z[21]
        g.p[16]=self.lo[16]+h*z[20]
        k=g.base.p
        k[4]=base[4]+(FAST[4]-base[4])*h*z[4]
        k[13]=base[5]+(FAST[5]-base[5])*h*z[4]
        k[15]=base[21]+(FAST[21]-base[21])*h*z[6]
        k[24]=base[15]+(FAST[15]-base[15])*h*z[10]
        out=self.root.act(e,v,w)
        # Predict the next tick from the current body and this controller's own action.
        # The 15 lower-body and waist actuators have zero stand offsets.
        f=self.features
        f[1:5]=(pitch,roll,u[0]*co+u[1]*si,u[1]*co-u[0]*si)
        f[5:24]=u[2:21];f[24:39]=q[7:22];f[39:54]=out[:15]-q[7:22]
        ax,ay,wx,wy=f@PREDICT
        self.estimate=(u[0]+co*ax-si*ay,u[1]+si*ax+co*ay,u[3]+wx,u[4]+wy)
        self.phase_speed=g.tau
        return out
def cases(rng,it,count,valid=False):
    batch=[]
    for j in range(count):
        k=j if valid else (it*3+j*4)%15
        seed=int(rng.integers(1571000,1579000) if valid else rng.integers(1531000,1570000))
        v=float(rng.uniform(.164,.253))
        w=[0.,.230,-.236,0.][k%4]
        n=int(rng.integers(159,196) if valid else rng.integers(111,153))
        parts=[(n,v,w)]
        pulses=[];terrain='flat'
        if k in (3,7,11):
            terrain='sill' if k!=7 else 'shards'
            parts=[(204 if valid else 176,.218,0.)]
        elif k in (6,10,14):
            pulses=[(25+n+int(rng.integers(-7,8)),float(rng.uniform(4.,7.7)),
                    float(rng.uniform(-42,42))+57.296*w*n*DT if k!=6 else float(rng.uniform(-180,180)))]
        elif k==12:
            parts=[(72,.158,0.),(78,.321,.134),(63,.196,-.174)]
        else:
            pulses=[(int(rng.integers(41,89)),float(rng.uniform(5.7,10.2)),float(rng.uniform(-180,180)))]
        batch.append(motion(seed,parts,pulses,float(rng.uniform(.395,.824)),25,90 if valid else 75,terrain))
    return batch
def objective(r):
    value,m=combo.objective(r)
    t=r.t
    heading=abs(t[-1,3]-r.ref[-1,2])
    return (value+2*(not r.fall)+.82*math.exp(-m/.061)+.35*math.exp(-heading/.15)-1.4*float(r.bad)),m
