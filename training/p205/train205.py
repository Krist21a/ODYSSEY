"""CEM under common random numbers. Whole task optimization including actuator/door dynamics."""
from control205 import *
def cost(r):
    if not r['success']:return 1250.+400*r['fall']+350*(r['position_error'] or .10)
    return float(-16*r['steady_cm']-4*r['step_cm']+.28*r['slip_mm']+6*r['brake_sway']+3*r['sway_cm']
      +16*r['reversal']+12*r['residual_cm']+12*r['back_cm']+15*max(0,r['extra']-1)+3*r['post']
      +650*r['position_error']+175*abs(r['cruise']-.446)+1.25*max(r['cadence']-128,0)
      +.31*r['jerk']+.16*r['arm_jerk']+3*abs(r['stagger']-7.6)+2*abs(r['endgap']-7.6)
      +2*r['lever_peak_N']+4*r['extra_impact_N']+7*abs(r['front']-2.5)+10*max(0,.25-r['overlap']))
def fitone(job):
    s,j,k,c=job;r=run205(c,k)
    return dict(index=j,fitseed=s,cost=cost(r),**r)
def sig5():
    return {f.name:sha(f) for f in [ROOT5/'control205.py',ROOT5/'train205.py',R5/'protocol.json',Z/'frozen.npz',W4/'control204.py']}
def aggregate(rows,n):
    z=np.array([r['cost'] for r in rows]).reshape(n,-1)
    return .65*z.mean(1)+.35*z.max(1)
def log5(*x):
    print(*x,flush=True)
    with open(R5/'training.log','a') as f:print(*x,file=f)
def learn5(rounds=3):
    cfg=read(R5/'protocol.json');seeds=cfg['seeds'];sg=sig5()
    starts=np.tile(init5,(3,1))
    starts[1,:4]=[6.135,.191,12.03,.329]
    starts[2,:4]=[6.05,.088,12.002,.361]
    with ProcessPoolExecutor(8) as pool:
        for t in range(rounds):
            batch=[];todo=[]
            for i,s in enumerate(seeds):
                path=R5/f'state_{s}_{t+1}.json'
                if path.is_file():
                    assert read(path)['signature']==sg
                    continue
                last=read(R5/f'state_{s}_{t}.json') if t else dict(mean=starts[i],sd=std5,steps=0)
                mu=np.array(last['mean']);sd=np.array(last['sd'])
                d=np.random.default_rng(s+t*10000).normal(size=(2,len(mu)))
                pop=np.clip(np.vstack([mu,mu+d*sd,mu-d*sd]),lo5,hi5)
                cases=[cfg['train'][n] for n in [(1,5),(3,7),(8,12)][t]]
                todo.append((path,s,pop,sd,last['steps']))
                batch.extend((s,j,p,c) for j,p in enumerate(pop) for c in cases)
            futures=[pool.submit(fitone,j) for j in batch]
            for path,s,pop,sd,steps in todo:
                rows=[q.result() for q in futures[:10]];futures=futures[10:]
                scores=aggregate(rows,len(pop));ix=scores.argsort()[:2]
                steps+=sum(r['steps'] for r in rows)
                mean=.77*pop[ix[0]]+.23*pop[ix[1]]
                put(path,dict(signature=sg,pop=pop,scores=scores,mean=mean,best=pop[ix[0]],sd=.6*sd+.4*pop[ix].std(0),rows=rows,steps=steps))
                log5(s,t+1,steps,'passed',sum(r['success'] for r in rows),'scores',scores.round(1).tolist())
        if (R5/'frozen.npz').exists():return
        candidates=[np.array(read(R5/f'state_{s}_{rounds}.json')['mean']) for s in seeds]
        rows=list(pool.map(fitone,[(seeds[j],j,k,c) for j,k in enumerate(candidates) for c in cfg['dev']]))
        scores=aggregate(rows,len(candidates))
        best=int(np.argmin(scores));put(R5/'choice.json',dict(signature=sg,candidates=candidates,rows=rows,scores=scores,best=best))
        for i,s in enumerate(seeds):
            part=[r for r in rows if r['index']==i]
            log5('validation',s,sum(r['success'] for r in part),scores[i],np.round(np.median([[r[k] or 0 for k in ['cruise','steady_cm','extra','reversal','brake_sway','position_error','slip_mm']] for r in part],axis=0),3).tolist())
        with (R5/'selected.part').open('wb') as f:np.savez(f,params=candidates[best],source=sha(R5/'choice.json'),seed=seeds[best])
        os.replace(R5/'selected.part',R5/'frozen.npz')
        log5('winner',seeds[best],sha(R5/'frozen.npz'))
if __name__=='__main__':learn5()
