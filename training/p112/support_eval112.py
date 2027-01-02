"""Separate post-freeze support-ankle test. Independent dev and held-out pressures."""
from support112 import *
from summary111 import comparison
CANDIDATES={'reference':(0.,0.,0.),'low':(.025,.16,.68),'brisk':(.053,.18,.72),
            'residual':(.055,.76,.66),'high':(.090,.38,.72),'soft':(.041,.36,.36)}
def one(job):
    s,k,g=job
    if k in ('reference','p111'):r,c=episode('p112' if k=='reference' else 'p111',s)
    else:
        c=Feet(CANDIDATES[k])
        src=CommandSource(c,s)
        r=rollout(s,Factory(src))
        r.angmom=momentum_trace(r)
    return dict(summarize(r),**measure_h(r),family=k,suite=g,hash=fingerprint(r),**metrics(r))
def panel2(a,b,x,y):
    return [('push',s) for _,s in panel(a,x)]+[('triple',s) for s in scenarios(b,y)]
def overview(rows,names):
    data=[]
    for k in names:
        a=[r for r in rows if r['family']==k]
        if not a:continue
        survival=sum(r['alive'] for r in a);precision=sum(r['precise'] for r in a)
        # Use matched pairs, to avoid rewarding the disappearance of high-momentum failures.
        prior={r['seed']:r for r in rows if r['family']=='reference' and r['alive']}
        pairs=[(r,prior[r['seed']]) for r in a if r['alive'] and r['seed'] in prior]
        dh=float(np.mean([v['h_rms']-p['h_rms'] for v,p in pairs])) if pairs else 0.
        rank=1.45*survival+.85*precision-22.*dh
        data.append(dict(family=k,alive=survival,precise=precision,paired=len(pairs),mean_dh=dh,rank=rank))
    return data
def main(n):
    seal()
    dev=panel2(8625100,8627400,12,12)
    test=panel2(8714000,8718000,36,24)
    assert not (SUP/'lock.json').exists()
    save(SUP/'dev_specs.json',dev);save(SUP/'specs.json',test)
    with ProcessPoolExecutor(n) as pool:
        a=list(pool.map(one,[(s,k,g) for g,s in dev for k in CANDIDATES]))
        save(SUP/'dev.json',a)
        stats=overview(a,CANDIDATES)
        for v in stats:print('dev',v,flush=True)
        # Keep the best nonzero experimental gain for paired diagnosis regardless of result.
        pick=max(stats[1:],key=lambda v:v['rank'])['family']
        save(SUP/'lock.json',dict(profiles=CANDIDATES,selected=pick,ranks=stats,specs=digest(SUP/'specs.json'),controller=digest(STORE/'final.npz'),
                                    model=digest(SUP/'ankle.npz'),script=digest(Path(__file__)),support=digest(HERE12/'support112.py')))
        names=['p111','reference',pick]
        b=list(pool.map(one,[(s,k,g) for g,s in test for k in names]))
    save(SUP/'episodes.json',b)
    rng=np.random.default_rng(112487)
    stats={}
    for g in ('push','triple','all'):
        sub=[r for r in b if g=='all' or g==r['suite']]
        st=overview(sub,names)
        base=[r for r in sub if r['family']=='reference']
        alt=[r for r in sub if r['family']==pick]
        assert [r['seed'] for r in base]==[r['seed'] for r in alt]
        metrics0={}
        for metric in ('alive','precise'):
            metrics0[metric]=comparison([r[metric] for r in base],[r[metric] for r in alt],rng)
        for metric in ('h_rms','h_p95','residual','peak_deg','slip_mm','blend_arm_jerk','blend_wrist_cm'):
            x=np.array([[p[metric],q[metric]] for p,q in zip(base,alt) if p['alive'] and q['alive'] and p.get(metric)!=None and q.get(metric)!=None])
            if not len(x):continue
            delta=x[:,1]-x[:,0]
            metrics0[metric]=dict(n=len(x),medians=np.median(x,0),paired_delta=np.median(delta),lower=int((delta<0).sum()),
                  ci=np.percentile(np.median(rng.choice(delta,(5000,len(x))),1),[2.5,97.5]))
        stats[g]=dict(counts=st,paired=metrics0)
        print(g,[(w['family'],w['alive'],w['precise']) for w in st],metrics0['h_rms'])
    save(SUP/'summary.json',stats)
if __name__=='__main__':main(int(sys.argv[1]))
