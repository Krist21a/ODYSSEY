from eval208 import *
def stats(seq):
    rows=list(seq)
    a=summary(rows)
    a.update(actions=sum(r['steps'] for r in rows),overrun=sum(r['over20'] for r in rows),p99_median=np.median([r['control_p99'] for r in rows]),sim_seconds=sum(r['elapsed'] for r in rows))
    return a
def sample(tag,begin):
    return data(O/f'{tag}_{begin}.json')
def dump():
    out={}
    for tag in ['main','nostyle']:
        h=data(O/tag/'history.json')
        out[tag]=dict(updates=h[-1]['total_updates'],samples=sum(r['samples'] for r in h),worker_seconds=sum(r['worker_seconds'] for r in h),batches=len(h),elapsed=sum(r['seconds'] for r in h),sampled_falls=sum(r['fall'] for r in h),first_grad=h[0]['gradcheck'],max_log_error=max(x['logprob_error'] for x in h))
    out['short']={t:stats(sample(t,2188000)) for t in ['New','NoBrake','NoStyle','NoUpdate','Balance']}
    out['allshort']={t:stats(sample(t,2188000)+sample(t,2188200)) for t in ['New','NoBrake']}
    out['long']={t:stats(sample(t,s)) for t,s in [('New',2189000),('Balance',2186000)]}
    out['speeds']={t:[dict(request=v,**stats([r for r in sample(t,2188100) if r['request']==v])) for v in [.38,.426,.448,.50,.60,.80]] for t in ['New','Balance']}
    before=sample('NoBrake',2188000)+sample('NoBrake',2188200)
    after=sample('New',2188000)+sample('New',2188200)
    assert [r['seed'] for r in before]==[r['seed'] for r in after]
    valid=[(a,b) for a,b in zip(before,after) if a['approach_done'] is not None and b['approach_done'] is not None and not a['fall'] and not b['fall']]
    deltas={}
    for k in ['terminal_sway','position_error','duration']:
        a=np.array([r[k] for r,b in valid]);b=np.array([r[k] for a,r in valid])
        interval=np.percentile(np.median(np.random.default_rng(208).choice(b-a,(10000,len(a))),axis=1),[2.5,97.5])
        deltas[k]=dict(n=len(a),old=np.median(a),new=np.median(b),paired=np.median(b-a),ci=interval)
    out['paired']=deltas
    put(O/'report.json',out)
    print(json.dumps(out,default=lambda v:v.tolist(),indent=1))
if __name__=='__main__':dump()
