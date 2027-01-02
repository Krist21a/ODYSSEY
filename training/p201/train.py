"""Bounded antithetic cross-entropy search over 13 gait, gaze, loading, brake and pre-reach parameters."""
from fusion import *
from concurrent.futures import ProcessPoolExecutor
F=OUT/'fit'
N=4
def inputs():
    files=[P/'fusion.py',P/'measures201.py',P/'train.py',D/'frozen.npz',T/'p115/advance.py',T/'p115/pace.py',T/'p115/run/advance_winner.npz',P/'human/18_01.npz']
    return {**sources(),**{p.relative_to(T).as_posix():sha(p) for p in files}}
def cost(r,ref):
    return float(1500*r['fall']+600*(not r['success'])+55*max(r['position_error'] or 0.,0.)+
        2.5*r['short']+1.3*r['count']-2.7*r['step_cm']+.09*r['cadence']+4*r['lat_acc']+
        .36*r['jerk']+.35*r['arm_jerk']+12*r['idle']+8*abs(r['lead']-ref)+10*max(0.,.35-r['overlap'])+
        .5*r['duration']+.38*r['lever_peak_N']+.32*r['door_peak_N']+r['slip_mm']*.025+2*r['extra_impact_N'])
def human():
    with np.load(P/'human/18_01.npz') as h:
        v=np.linalg.norm(np.gradient(h['root'][:,:2],1/120,axis=0),axis=1)
        moving=np.convolve(v,np.ones(21)/21,'same')
        lift=h['world'][:,16,2]-h['root'][:,2]
        rest=np.flatnonzero(moving<.19)[0];rise=np.flatnonzero(lift>lift[0]+.05)[0]
        return float(np.clip((rest-rise)/120,.25,.95))
def trial(args):
    j,c,g,ref=args
    r=episode(c,g)
    return dict(candidate=j,loss=cost(r,ref),**r)
def batch(pool,group,options,ref):
    data=list(pool.map(trial,[(j,c,g,ref) for j,g in enumerate(options) for c in group]))
    scores=np.array([a['loss'] for a in data]).reshape(len(options),-1)
    return data,.68*scores.mean(1)+.32*scores.max(1)
def train(rounds=4):
    base.verify();F.mkdir(parents=True,exist_ok=True)
    s=read(RUN/'cases.json')
    cp=F/'state.npz';sig=inputs();ref=human()
    print('CMU18_01 reference lead',ref,flush=True)
    sigma=np.array([.005,.060,.018,.047,.005,.103,.11,.031,.108,.182,.053,.106,.13])
    lo=np.array([-.005,-.16,-.04,.135,-.008,.35,.32,.055,-.21,.93,.22,-.18,.78])
    hi=np.array([.014,.09,.045,.37,.022,.81,.77,.18,.31,1.76,.51,.26,1.40])
    start=steps=episodes=0;mu=INIT.copy();elite=[]
    if cp.exists():
        with np.load(cp) as a:
            assert json.loads(str(a['sources']))==sig
            start=int(a['updates']);mu=a['mean'];sigma=a['sigma'];elite=list(a['elite'])
            steps=int(a['steps']);episodes=int(a['episodes'])
    with ProcessPoolExecutor(7) as pool:
        for k in range(start,rounds):
            noise=np.random.default_rng(24201+k).normal(size=(3,len(mu)))
            v=np.clip(np.vstack([mu,mu+sigma*noise,mu-sigma*noise]),lo,hi)
            group=[s['train'][(k*2+i)%8] for i in (0,1,5)]
            rows,obj=batch(pool,group,v,ref)
            ix=np.argsort(obj)[:3]
            mu=.17*mu+.83*np.average(v[ix],axis=0,weights=[.55,.30,.15])
            sigma=.56*sigma+.44*np.std(v[ix],axis=0)
            elite.append(v[ix[0]])
            steps+=sum(r['steps'] for r in rows);episodes+=len(rows)
            put(F/f'round{k+1}.json',dict(rows=rows,scores=obj,options=v))
            assert inputs()==sig
            np.savez(F/'tmp.npz',steps=steps,episodes=episodes,updates=k+1,seed=24201,mean=mu,sigma=sigma,elite=elite,sources=json.dumps(sig),target_lead=ref)
            os.replace(F/'tmp.npz',cp)
            print('Round',k+1,'steps',steps,'success',sum(r['success'] for r in rows),'scores',obj.round(2),'mean',mu.round(3),flush=True)
        v=np.vstack([INIT,*elite,mu])
        rows,obj=batch(pool,s['tune'],v,ref)
        put(F/'tune.json',dict(rows=rows,scores=obj,options=v))
        i=int(np.argmin(obj))
        np.savez(F/'selected.npz',params=v[i],index=i,sources=json.dumps(sig),reference=ref)
        print('tune',obj.round(3),'winner',i,v[i],flush=True)
if __name__=='__main__':train(int(sys.argv[1]) if len(sys.argv)>1 else 4)
