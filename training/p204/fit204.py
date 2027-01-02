from control204 import *
def objective4(r):
    if not r['success']:return 1200.+200*r['fall']+250*(r['position_error'] or .15)
    a=r['sole50']
    return float(.63*r['slip_mm']+.65*a['slip_mm_m']+5.*a['peak_bw']+.02*r['work_J']+.04*r['jerk29']
      +5*r['sway_cm']+7*r['reversal']+9*r['residual_cm']+8*r['extra']+r['late']+.3*r['jerk']
      +.20*r['arm_jerk']+15*r['lat_acc']+405*r['position_error']+14*abs(r['lead']-.68)
      -3*r['steady_cm']+2*abs(abs(r['stagger'])-9)+2*abs(r['front']-2.6)+r['lever_peak_N']+6*r['extra_impact_N']
      +275*abs(r['cruise']-.43)+.5*max(0,r['cadence']-129))
def job4(item):
    seed,n,k,c=item
    r=run204(c,k,net=seed)
    return dict(net=seed,index=n,score=objective4(r),**r)
def learn(rounds=2):
    cfg=read(R4/'protocol.json');seeds=cfg['seed']
    sig={p.name:sha(p) for p in [W4/'control204.py',W4/'fit204.py',W4/'lab/sole.py',R4/'protocol.json',*[R4/f'net{s}.npz' for s in seeds]]}
    def record(*a):
        print(*a,flush=True)
        with open(R4/'fit.log','a') as f:print(*a,file=f)
    with ProcessPoolExecutor(7) as ex:
        for t in range(rounds):
            trials=[];pending=[]
            for s in seeds:
                dst=R4/f'cem{s}_{t+1}.json'
                if dst.is_file():
                    assert read(dst)['sources']==sig
                    continue
                state=read(R4/f'cem{s}_{t}.json') if t else dict(mean=center4,sigma=scale4)
                m=np.array(state['mean']);sd=np.array(state['sigma'])
                noise=np.random.default_rng(s+t*1000).normal(size=(2,len(m)))
                pop=np.clip(np.vstack([m,m+sd*noise,m-sd*noise]),center4-1.8*scale4,center4+1.8*scale4)
                pending.append((s,dst,pop,sd))
                trials.extend([(s,i,k,c) for i,k in enumerate(pop) for c in cfg['train'][2*t:2*t+2]])
            if not trials:continue
            futures=[ex.submit(job4,o) for o in trials]
            for s,dst,pop,sd in pending:
                rows=[f.result() for f in futures[:10]];futures=futures[10:]
                obj=np.array([a['score'] for a in rows]).reshape(-1,2)
                scores=.6*obj.mean(1)+.4*obj.max(1)
                ix=scores.argsort()[:2];mu=.68*pop[ix[0]]+.32*pop[ix[1]]
                put(dst,dict(sources=sig,mean=mu,sigma=.60*sd+.4*pop[ix].std(0),best=pop[ix[0]],scores=scores,pop=pop,rows=rows))
                record('CEM',s,t+1,'steps',sum(r['steps'] for r in rows),'scores',scores.round(2).tolist())
        if (R4/'frozen.npz').is_file():return
        candidates=[(s,read(R4/f'cem{s}_{rounds}.json')['mean']) for s in seeds]
        rows=list(ex.map(job4,[(s,i,np.asarray(k),c) for i,(s,k) in enumerate(candidates) for c in cfg['validation']]))
        obj=np.array([a['score'] for a in rows]).reshape(len(candidates),-1)
        scores=.7*obj.mean(1)+.3*obj.max(1);best=int(np.argmin(scores))
        put(R4/'selection.json',dict(sources=sig,candidates=candidates,scores=scores,rows=rows))
        s,k=candidates[best]
        np.savez(R4/'frozen.npz',weights=k,net=s,source=sha(R4/'selection.json'))
        record('frozen',s,scores.tolist(),sha(R4/'frozen.npz'))
if __name__=='__main__':learn()
