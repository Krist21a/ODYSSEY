"""Post-freeze system-identification experiment, kept separate from P1.12.
Identify how ankle commands change centroidal angular momentum in one physical tick.
Perturbed dynamics run only in offline calibration, never in the test or live actor.
"""
from select112 import *
from observer110 import nominal
from g1_env import _template
import copy
SUP=STORE/'support'
@lru_cache(maxsize=1)
def space():
    m=copy.copy(_template())
    ids=[m.body(s+'_ankle_roll_link').id for s in ('left','right')]
    geoms=np.array([np.flatnonzero((m.geom_bodyid==j)&(m.geom_type==mj.mjtGeom.mjGEOM_SPHERE)) for j in ids])
    return m,mj.MjData(m),np.asarray(ids),m.geom_pos[geoms]
def load_estimate(q):
    m,d,ids,local=space()
    d.qpos[:]=q
    mj.mj_kinematics(m,d)
    z=(local@d.xmat[ids].reshape(2,3,3).transpose(0,2,1)+d.xpos[ids,None,:])[:,:,2].min(1)-.005
    return np.clip((.004-z)/.005,0.,1.)
def basis(q):
    a,b=load_estimate(q)
    return np.array([[a,0],[0,a],[b,0],[0,b]])/max(a+b,.5)
ANKLE=np.array([4,5,10,11])
def response(q,u,ctrl):
    m,d,ix,local=space()
    d.qpos[:]=q;d.qvel[:]=u;d.qacc_warmstart.fill(0.)
    d.ctrl[:]=ctrl
    mj.mj_step(m,d,nstep=10)
    return local_h(centroid(d.qpos,d.qvel),q)[:2]
def identify(s):
    r,_=episode('p112',s)
    t=s['pulses'][0][0]
    result=[]
    for i in range(t+3,min(t+68,r.n)):
        q=r.q[i];u=r.u[i];ctrl=r.ctrl[i+1]
        B=basis(q)
        if B.sum()<1.4:continue
        dz=np.zeros(29);J=np.zeros((2,2))
        for j in (0,1):
            dz[ANKLE]=.008*B[:,j]
            J[:,j]=(response(q,u,ctrl+dz)-response(q,u,ctrl-dz))/.016
        result.append(J)
    return np.array(result)
def calibration(n):
    seal()
    specs=[s for label,s in panel(8619000,18)]
    with ProcessPoolExecutor(n) as pool:values=list(pool.map(identify,specs))
    fit=np.concatenate(values[:14]);dev=np.concatenate(values[14:])
    B=np.median(fit,axis=0)
    # Penalize high-gain directions with a second moment instead of inverting the median.
    second=np.mean(fit.transpose(0,2,1)@fit,axis=0)
    K=-np.linalg.solve(second+np.eye(2)*1.2,fit.mean(0).T)
    SUP.mkdir(exist_ok=True,parents=True)
    np.savez(SUP/'ankle.npz',gain=K,median=B,dev=dev,train=fit)
    info=dict(n=len(fit),dev=len(dev),B=B,K=K,dev_response=np.mean(dev@K,axis=0))
    save(SUP/'fit.json',info);print(info)
@lru_cache(maxsize=1)
def read_gain():
    with np.load(SUP/'ankle.npz') as z:return z['gain']
class Feet(Controller):
    def __init__(self,z):
        super().__init__()
        self.zfit=z;self.ankle=np.zeros(4);self.solver=read_gain()
    def act(self,e,v=0.,w=0.,cue=0):
        out=super().act(e,v,w,cue)
        t=self.tracker.age
        if 1<=t<=67:
            gain,ratio,rise=self.zfit
            q=e.data.qpos
            # Observed momentum minus a partial reference. No foot contact sensor.
            err=self.err12[:2]+(1.-ratio)*self.Href[:2]
            x=gain*min(1.,t/4.,max(0.,(65-t)/21.))*(.60 if not v else 1.)
            desired=np.clip(basis(q)@(self.solver@(np.clip(err,-1.7,1.7)*x)),-.022,.022)
            self.ankle+=rise*(desired-self.ankle)
        elif np.max(abs(self.ankle))>1.e-7:self.ankle*=.5
        else:return out
        delta=np.zeros(15);delta[ANKLE]=self.ankle
        self.actor.base.correct_observer(e,delta)
        out[:15]+=delta;self.tracker.record(e,out)
        return out
if __name__=='__main__':calibration(int(sys.argv[1]))
