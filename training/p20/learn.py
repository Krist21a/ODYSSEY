"""Residual learning from full closed-loop physics episodes. Common random numbers within a generation."""
from session import *
from concurrent.futures import ProcessPoolExecutor
import argparse
from p20.arm.servo import RANGE
D=RUN/'fit'
SPEED=.385
SEED=173001
LIMITS=RANGE*np.array([.70,.83,.71,.79,.84,.93])
def sources():
    refs=['p113/run/lock.json','p113/weight13/choice.json','p115/walk.py','p115/run/teacher.npz','p115/run/frozen.npz',
          'p116/cabinet.py','p20/arm/kinematic.py','p20/arm/servo.py','p20/session.py','p20/walk20.py','p20/run/cases.json','p20/learn.py']
    return {rel:sha(T/rel) for rel in refs}
class Residual:
    # A bounded affine policy. Inputs are dock error and measured contact only.
    def __init__(self,theta):
        self.z=np.asarray(theta,float)
        self.door=self.lever=0.
    def predict(self,e):
        x,y,a=np.clip(e/[.025,.035,.075],-1.4,1.4)
        z=self.z;v=z[:6].copy()
        v[0]+=z[6]*x;v[2]+=z[7]*x;v[4]+=z[8]*(.6*y+.4*a)
        return np.tanh(v)*LIMITS
    def adapt(self,p,phase,mon):
        z=self.z
        self.door+=.17*(min(mon.fd/3.,1.)-self.door)
        self.lever+=.17*(min(mon.fl/4.,1.)-self.lever)
        r=p.copy()
        r[0]+=z[9]*self.door*.006
        r[2]+=z[10]*self.lever*.007
        r[5]+=z[11]*min(1.,self.door+self.lever)*.12
        return np.clip(r,-RANGE,RANGE)
def loss(r):
    cost=(800.*r['fall']+320.*(not r['success'])+100.*(not r['opened'])+90.*(not r['touched'])+45.*(not r['cleared'])+
          4.*r['extra_impact_N']+.65*r['door_peak_N']+1.35*r['lever_peak_N']+1.8*r['max_depth_mm']+
          .04*r['arm_work']+1.1*r['contact_impulse_Ns']+.45*r['duration'])
    return float(cost)
def trial(job):
    s,p,idx=job
    r=episode(s,'p115',SPEED,Residual(p))
    return dict(idx=idx,loss=loss(r),**r)
def batch(pool,cases,options):
    jobs=[(s,p,j) for j,p in enumerate(options) for s in cases]
    data=list(pool.map(trial,jobs))
    stats=np.array([r['loss'] for r in data]).reshape(len(options),-1)
    scores=stats.mean(1)*.66+stats.max(1)*.34+.035*np.mean(np.square(options),axis=1)
    return data,scores
def train(updates=4,workers=5):
    base.verify();spec=read(RUN/'cases.json');sig=sources()
    D.mkdir(exist_ok=True,parents=True)
    cp=D/'state.npz'
    it=0;mu=np.zeros(12);sigmas=np.array([.66]*6+[.39]*3+[.45]*3)
    leaders=[];nsteps=episodes=0
    if cp.exists():
        with np.load(cp) as z:
            it=int(z['it']);mu=z['mu'];sigmas=z['sigma'];nsteps=int(z['steps']);episodes=int(z['episodes'])
            leaders=list(z['elite']);assert json.loads(str(z['hashes']))==sig
    origin=time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for i in range(it,updates):
            noise=np.random.default_rng(SEED+i).standard_normal((3,len(mu)))
            cand=np.clip(np.vstack([mu,mu+noise*sigmas,mu-noise*sigmas]),-1.8,1.8)
            chosen=[spec['train'][(i*2+h)%8] for h in (0,1,4)]
            rows,cost=batch(pool,chosen,cand)
            winners=np.argsort(cost)[:3]
            leaders.append(cand[winners[0]])
            mu=.25*mu+.75*np.average(cand[winners],axis=0,weights=[.54,.31,.15])
            sigmas=np.maximum(.148,.46*sigmas+.54*np.std(cand[winners],axis=0))
            nsteps+=sum(r['steps'] for r in rows);episodes+=len(rows)
            put(D/f'update_{i+1}.json',dict(scores=cost,options=cand,rows=rows))
            assert sources()==sig
            tmp=D/'next.npz'
            np.savez(tmp,it=i+1,mu=mu,sigma=sigmas,steps=nsteps,episodes=episodes,elite=leaders,seed=SEED,hashes=json.dumps(sig))
            os.replace(tmp,cp)
            print('update',i+1,'objective',np.round(cost,2),'success',sum(r['success'] for r in rows),'steps',nsteps,'time',round(time.perf_counter()-origin,1),flush=True)
        opts=np.vstack([np.zeros(12),*leaders,mu])
        rows,cost=batch(pool,spec['tune'],opts)
        best=int(np.argmin(cost))
        put(D/'selection.json',dict(scores=cost,candidates=opts,best=best,rows=rows))
        assert sources()==sig
        np.savez(D/'frozen.npz',theta=opts[best],index=best,speed=SPEED,hashes=json.dumps(sig),steps=nsteps,episodes=episodes,updates=updates,seed=SEED)
        print('TUNE',np.round(cost,3),'best',best,'selected',opts[best],flush=True)
def frozen():
    with np.load(D/'frozen.npz') as z:
        assert json.loads(str(z['hashes']))==sources()
        return Residual(z['theta'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=5);p.add_argument('--updates',type=int,default=4)
    a=p.parse_args();train(a.updates,a.workers)
