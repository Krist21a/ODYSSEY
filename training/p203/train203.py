"""Paired elite selection on whole FIRST LIGHT rollouts. Leave the upper-level policy and body model frozen."""
from locomotion203 import *
CP=Z/'state.npz'
# duration, speed ceiling, original clock slope, sagittal stagger, initiation, distance lead, entry speed,
# ankle speed gain, terminal phase (half-turns), phase gain, reach pitch/yaw and ankle
init=np.array([6.28,.505,.70,.072,.11,.015,.374,.0,12.055,.35,.155,.13,.003,.045])
std=np.array([.064,.025,.07,.012,.026,.007,.022,.055,.09,.114,.019,.033,.005,.052])
lo=np.array([5.85,.45,.38,.042,.045,-.012,.30,-.10,11.45,.10,.11,.065,-.014,-.04])
hi=np.array([6.51,.585,.96,.091,.175,.037,.445,.18,12.25,.73,.197,.172,.013,.215])
def signature():
    return {**inputs(),**{p.relative_to(T).as_posix():sha(p) for p in [J/'locomotion203.py',J/'common203.py',J/'train203.py',J/'reach/control.py',J/'reach/transition.py',P/'guide.py',OUT/'plan.json',F/'selected.npz',H/'motor202.py',H/'hold202.py',Q/'selected.npz']}}
def loss(r,ref):
    if not r['success']:return 900.+600*r['fall']+200.*(r['position_error'] or .1)
    gap=abs(r['stagger']);span=abs(r['endgap'])
    return float(7*r['sway_cm']+3*r['post']+10*r['reversal']+7*r['back_cm']+6*r['residual_cm']+21*max(0,r['extra']-1)+3*r['late']
      +.6*r['jerk']+.20*r['arm_jerk']+19*r['lat_acc']+.17*r['slip_mm']+355*r['position_error']
      +6*abs(ref-r['lead'])+12*max(.26-r['overlap'],0)+9*r['idle']-8*r['step_cm']-6*r['steady_cm']
      +4*abs(gap-9.5)+1.5*abs(span-9.5)+6*abs(span-gap)+2*abs(r['waist']-9.3)
      +8*abs(r['front']-2.6)+.6*r['door_peak_N']+.7*r['lever_peak_N']+r['count']+6*r['extra_impact_N'])
def train_one(job):
    j,p,c,ref=job
    r=run203(c,p)
    return dict(index=j,loss=float(loss(r,ref)),**r)
def batch(pool,pop,cases,ref):
    rows=list(pool.map(train_one,[(j,p,c,ref) for j,p in enumerate(pop) for c in cases]))
    costs=np.array([r['loss'] for r in rows]).reshape(len(pop),-1)
    return rows,.70*costs.mean(1)+.30*costs.max(1)
def describe(rows,obj):
    j=int(np.argmin(obj));best=[r for r in rows if r['index']==j]
    print('scores',obj.round(1),'best',j,'median sway, post, late, extra, jerk, lead, stagger, err',
    np.median([[r[k] or 0 for k in ('sway_cm','post','late','extra','jerk','lead','stagger','position_error')] for r in best],axis=0).round(3),flush=True)
def train(rounds=5):
    Z.mkdir(exist_ok=True,parents=True)
    base.verify();sig=signature();s=read(RUN/'cases.json');from p201.train import human
    ref=human()
    mu=init.copy();sigma=std.copy();elite=[];start=steps=episodes=0
    if CP.exists():
        with np.load(CP) as a:
            assert json.loads(str(a['sources']))==sig
            start=int(a['updates']);mu=a['mean'];sigma=a['sigma'];elite=list(a['elite'])
            steps=int(a['steps']);episodes=int(a['episodes'])
    print('start',start,ref)
    with ProcessPoolExecutor(8) as pool:
        for k in range(start,rounds):
            noise=np.random.default_rng(352003+k).normal(size=(3,len(mu)))
            pop=np.clip(np.vstack([mu,mu+noise*sigma,mu-noise*sigma]),lo,hi)
            cases=[s['train'][(2*k+i)%8] for i in (0,1,5)]
            rows,obj=batch(pool,pop,cases,ref);ix=np.argsort(obj)[:3]
            mu=.15*mu+.85*np.average(pop[ix],axis=0,weights=[.57,.30,.13])
            sigma=.58*sigma+.42*np.std(pop[ix],axis=0)
            elite.append(pop[ix[0]])
            put(Z/f'round{k+1}.json',dict(candidates=pop,scores=obj,rows=rows))
            steps+=sum(r['steps'] for r in rows);episodes+=len(rows)
            assert signature()==sig
            with (Z/'checkpoint.part').open('wb') as f:
                np.savez(f,mean=mu,sigma=sigma,elite=elite,steps=steps,episodes=episodes,updates=k+1,ref=ref,sources=json.dumps(sig))
            os.replace(Z/'checkpoint.part',CP)
            print('round',k+1,steps);describe(rows,obj)
        candidates=np.vstack([mu,elite,init])
        rows,obj=batch(pool,candidates,s['tune'],ref)
        put(Z/'tune.json',dict(candidates=candidates,scores=obj,rows=rows))
        describe(rows,obj)
        j=np.argmin(obj)
        np.savez(Z/'selected.npz',params=candidates[j],index=j,source=sha(CP),scores=obj)
        print(candidates[j])
if __name__=='__main__':train()
