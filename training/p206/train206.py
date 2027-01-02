from pilot206 import *
def reward(r):
    target=r['request'];v=r['cruise'];gap=r['step_cm']
    events=[t for t,x,j in r['steps_log'] if 1.<t<(r['approach_done'] or r['duration'])-.75]
    cv=np.std(np.diff(events)) if len(events)>2 else .3
    return float(3*r['success']-12*r['fall']-16*abs(target-v)-.28*abs(100*target*.519-gap)-.035*abs(r['cadence']-116)
        -.027*r['sample_slip']-.004*r['energy']-.17*r['sample_peak']-.005*r['jerk']-3*r.get('style',1.)-9*cv
        -.15*r['brake_sway']-.25*r['reversal']-8*(r['position_error'] or .04)-abs(.52-r['toe']))
def rollout(job):
    case,w,seed,limit=job
    r=run206(case,'ES',net=w,seed=seed,horizon=limit)
    return {k:r[k] for k in ['seed','steps','success','fall','duration','cruise','travel','step_cm','cadence','sample_slip','elapsed','hash']}|dict(value=reward(r),case=case)
def update(w,m,v,step,eps,values,sigma):
    diff=values[:,0]-values[:,1]
    grad=np.mean(eps*np.clip(diff,-1.8,1.8)[:,None,None],axis=0)/(2*sigma)
    m=.9*m+.1*grad;v=.999*v+.001*grad**2
    w=w+.028*m/(1-.9**step)/(np.sqrt(v/(1-.999**step))+1e-7)
    return w,m,v,grad
def train(seed,ex,n=5):
    path=R6/f'es{seed}.npz';history=[]
    w=np.random.default_rng(seed).normal(0,.018,(16,10));m=w*0;v=m.copy();start=0
    if path.exists():
        a=np.load(path);start=int(a['step']);w,m,v=a['w'],a['m'],a['v'];history=read(path.with_suffix('.json'))[:start]
    for step in range(start+1,n+1):
        rng=np.random.default_rng(seed*100+step);eps=rng.normal(size=(5,16,10));sig=.058
        jobs=[]
        for j,e in enumerate(eps):
            i=2161000+(seed-61601)*300+step*10+j
            c=flatcase(i,float(rng.uniform(3.87,4.1)) if step<5 else float(rng.uniform(2.11,2.25)),[.448,.453,.46,.477,.448][j])
            for sign in [1,-1]:jobs.append((c,w+sign*sig*e,seed,196 if step==1 else (326 if step<4 else None)))
        start_t=time.perf_counter();trials=list(ex.map(rollout,jobs));ret=np.array([r['value'] for r in trials]).reshape(-1,2)
        prev=w.copy();w,m,v,grad=update(w,m,v,step,eps,ret,sig)
        assert np.isfinite(w).all() and np.linalg.norm(w-prev)>0
        rec=dict(step=step,seed=seed,change=np.linalg.norm(w-prev),gnorm=np.linalg.norm(grad),mean=ret.mean(),ticks=sum(r['steps'] for r in trials),seconds=time.perf_counter()-start_t)
        print(rec,flush=True);history.append(dict(**rec,trials=trials))
        put(path.with_suffix('.json'),history)
        np.savez(path,w=w,m=m,v=v,seed=seed,step=step,sigma=sig,grad=grad)
        with np.load(path) as a:
            test=update(a['w'],a['m'],a['v'],step+1,eps,ret,sig)
            assert all(np.array_equal(x,y) for x,y in zip(test,update(w,m,v,step+1,eps,ret,sig)))
        np.savez(R6/f'es{seed}_{step}.npz',w=w,m=m,v=v,step=step,seed=seed)
if __name__=='__main__':
    with ProcessPoolExecutor(10) as ex:
        for seed in read(R6/'protocol.json')['seeds']:train(seed,ex)
