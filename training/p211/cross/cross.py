"""Paired contact transfer across independently frozen gait and cabinet versions."""
from prepare import *
import trial211 as new
import trial as old
import csv
def compare(job):
    gait,c,tag=job;seed=c['seed']
    src=source(gait,seed);n=norm(seed)
    base=dict(gait=gait,seed=seed,tag=tag,condition=c['condition'],operable=c['condition'] not in ('locked','overload'))
    if not n.exists():
        return dict(base,arrival=False,success=False,budget=False,exit=False,reason='nominal gait failed')
    out=X5/'records'/f"{seed}_{c['condition']}_{tag}.npz"
    try:
        if tag=='P211':r=new.run211(c,src,dest=out,ref=np.load(n))
        else:r=old.run210(c,src,method='active',dest=out)
    except AssertionError as err:
        if tag!='P210':raise
        import traceback
        msg=traceback.format_exc()
        if 'probe_angle' not in msg:raise
        return dict(base,arrival=True,success=False,budget=False,exit=False,reason='P210 probe precondition failed')
    with np.load(out) as a:
        assert np.isclose(r['peak'],a['contacts2'][:,1].max())
        assert np.isclose(r['impulse'],a['contacts2'][:,1].sum()*.002)
    budget=r['peak']<=20 and r['impulse']<=2.5
    safe=budget and r['clear'] and r['stable'] and not r['power'] and r['contact'] and not r['fall']
    return dict(base,arrival=True,success=r['success'],budget=bool(budget and r['success']),exit=bool(safe),guard=r['tripped'],action=r['action'],peak=r['peak'],impulse=r['impulse'],power=r['power'],fall=r['fall'],stable=r['stable'],clear=r['clear'],probe_angle=r['probe_angle'],duration=r['duration'],source=a5.sha(src),sha=a5.sha(out))
if __name__=='__main__':
    (X5/'records').mkdir(exist_ok=True)
    cases=list(items());assert len(cases)==68
    code=[Path(new.__file__),Path(old.__file__),Path(__file__),*sorted((D5/'p211/run/models').glob('*.npz'))]
    a5.put(X5/'methods.json',{str(p.relative_to(D5)):a5.sha(p) for p in code})
    rows=[]
    with ProcessPoolExecutor(5) as ex:
        for r in ex.map(compare,[(g,c,t) for g,c in cases for t in ('P210','P211')]):
            rows.append(r)
            if len(rows)%8==0:
                a5.put(X5/'trials.json',rows);print(len(rows),r['tag'],r['seed'],r['condition'],flush=True)
    with open(X5/'paired.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
    results=[]
    for g in ('P205','P204'):
        for tag in ('P210','P211'):
            sub=[r for r in rows if r['gait']==g and r['tag']==tag]
            op=[r for r in sub if r['operable']];l=[r for r in sub if not r['operable']]
            def stat(q,k):
                v=[r[k] for r in q if k in r]
                return [float(x) for x in np.percentile(v,[50,95,100])] if v else []
            b=dict(gait=g,tag=tag,operable=len(op),success=sum(r['success'] for r in op),budget=sum(r['budget'] for r in op),blocked=len(l),safe=sum(r['exit'] for r in l),false_power=sum(r.get('power',False) for r in l),falls=sum(r.get('fall',False) for r in sub),missing=sum('reason' in r for r in sub),peak_operable=stat(op,'peak'),peak_blocked=stat(l,'peak'),impulse_operable=stat(op,'impulse'),impulse_blocked=stat(l,'impulse'))
            print(b);results.append(b)
    a5.put(X5/'summary.json',results)
