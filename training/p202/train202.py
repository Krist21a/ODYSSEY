"""Antithetic CEM optimizing a causal final-approach controller in MuJoCo."""
from motor202 import *
from p201.train import human
CP=Q/'state.npz'
# travel duration, advance lift, transition lead and duration, terminal mix,
# forward/lateral position and velocity, ankle damping, stance, anticipation, elbow
init=np.array([6.55,.34,.15,.31,.71,.47,.50,.14,.14,.32,.028,1.18,-.04])
lo=np.array([6.36,.02,-.13,.16,.20,.02,.05,.02,.02,.05,-.005,.60,-.22])
hi=np.array([6.69,.73,.27,.64,1.,1.,1.35,.32,.39,.74,.065,1.9,.09])
std=np.array([.063,.14,.094,.091,.174,.20,.23,.054,.098,.16,.015,.27,.064])
def signature():
    return {**inputs(),**{p.relative_to(T).as_posix():sha(p) for p in [H/'motor202.py',H/'train202.py',P/'guide.py',OUT/'plan.json',F/'selected.npz']}}
def loss(r,ref):
    if not r['success']:return 800+400*r['fall']+120*(r['position_error'] or .20)
    return (6*r['sway_cm']+3*r['post']+1.5*r['recoil']+10*max(0,r['extra']-1)+5*r['late']+2*r['count']+
      .47*r['jerk']+.40*r['arm_jerk']+23*r['lat_acc']+.065*r['slip_mm']+170*r['position_error']+
      15*abs(ref-r['lead'])+20*max(.24-r['overlap'],0)+12*r['idle']-1.25*r['step_cm']+.6*r['door_peak_N'])
def train_one(job):
    j,p,c,ref=job
    r=drive(c,p)
    return dict(index=j,loss=float(loss(r,ref)),**r)
def batch(pool,pop,cases,ref):
    rows=list(pool.map(train_one,[(j,p,c,ref) for j,p in enumerate(pop) for c in cases]))
    costs=np.array([r['loss'] for r in rows]).reshape(len(pop),-1)
    return rows,.70*costs.mean(1)+.30*costs.max(1)
def describe(rows,obj):
    j=int(np.argmin(obj));best=[r for r in rows if r['index']==j]
    print('scores',obj.round(1),'best',j,'median sway, post, late, extra, jerk, lead, recoil, err',
    np.median([[r[k] or 0 for k in ('sway_cm','post','late','extra','jerk','lead','recoil','position_error')] for r in best],axis=0).round(3),flush=True)
def train(rounds=5):
    Q.mkdir(exist_ok=True,parents=True)
    base.verify();sig=signature();s=read(RUN/'cases.json');ref=human()
    mu=init.copy();sigma=std.copy();elite=[];start=steps=episodes=0
    if CP.exists():
        with np.load(CP) as a:
            assert json.loads(str(a['sources']))==sig
            start=int(a['updates']);mu=a['mean'];sigma=a['sigma'];elite=list(a['elite'])
            steps=int(a['steps']);episodes=int(a['episodes'])
    print('start',start,ref)
    with ProcessPoolExecutor(7) as pool:
        for k in range(start,rounds):
            noise=np.random.default_rng(250202+k).normal(size=(3,len(mu)))
            pop=np.clip(np.vstack([mu,mu+noise*sigma,mu-noise*sigma]),lo,hi)
            cases=[s['train'][(2*k+i)%8] for i in (0,1,5)]
            rows,obj=batch(pool,pop,cases,ref);ix=np.argsort(obj)[:3]
            mu=.15*mu+.85*np.average(pop[ix],axis=0,weights=[.57,.30,.13])
            sigma=.58*sigma+.42*np.std(pop[ix],axis=0)
            elite.append(pop[ix[0]])
            put(Q/f'round{k+1}.json',dict(candidates=pop,scores=obj,rows=rows))
            steps+=sum(r['steps'] for r in rows);episodes+=len(rows)
            assert signature()==sig
            with (Q/'checkpoint.part').open('wb') as f:
                np.savez(f,mean=mu,sigma=sigma,elite=elite,steps=steps,episodes=episodes,updates=k+1,ref=ref,sources=json.dumps(sig))
            os.replace(Q/'checkpoint.part',CP)
            print('round',k+1,steps);describe(rows,obj)
        candidates=np.vstack([mu,elite,init])
        rows,obj=batch(pool,candidates,s['tune'],ref)
        put(Q/'tune.json',dict(candidates=candidates,scores=obj,rows=rows))
        describe(rows,obj)
        j=np.argmin(obj)
        np.savez(Q/'selected.npz',params=candidates[j],index=j,source=sha(CP),scores=obj)
        print(candidates[j])
if __name__=='__main__':train()
