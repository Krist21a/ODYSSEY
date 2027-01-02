"""Separate transfer test. Keep cabinet, gravity and reset ranges; add 1.93 m of open floor."""
from corridor203 import *
from p202.lab.force import replay
from p202.lab.metrics import measure
L=Z/'corridor'
def trial_long(job):
    i,tag=job;c=scenario(i,'long');d,p=route(c,1.93,8,.463)
    path=L/f"{i}_{tag}.npz"
    if tag=='P203':r=run203(d,p,dest=path)
    elif tag=='P202':r=corrected(d,read(A/'calibration.json')['chosen'],dest=path)
    else:r=guided(d,read(OUT/'plan.json')['selected'],dest=path)
    with np.load(path) as x:a=dict(x)
    f=replay(a);f['source']=sha(path)
    assert json.loads(str(a['scenario']))==d
    if r['approach_done'] is not None:
        row,ev=measure(a,f)
        valid=[e for e in ev if 1.5<e['on_s']<r['approach_done']-1.2]
        if valid:
            row['steady_cm']=np.median([e['gap_cm'] for e in valid])
            row['cadence']=60/np.median(np.diff([e['on_s'] for e in valid]))
    else:row=dict(seed=i,success=r['success'],fall=r['fall'],source=sha(path))
    return dict(tag=tag,distance=d['dist'],path=path.name,**row)
if __name__=='__main__':
    jobs=[(i,t) for i in range(2112300,2112308) for t in ('P201','P202','P203')]
    put(L/'protocol.json',dict(extra=1.93,extra_half_cycles=8,seconds_per_half_cycle=.463,jobs=jobs,policy=sha(Z/'frozen.npz'),script=sha(Path(__file__))))
    rows=[]
    with ProcessPoolExecutor(7) as ex:
        for row in ex.map(trial_long,jobs):
            rows.append(row);put(L/'results.json',rows)
            if not row['success']:print(row['tag'],row['seed'],'fall',row['fall'],flush=True)
    for t in ('P201','P202','P203'):
        part=[r for r in rows if r['tag']==t]
        print(t,sum(r['success'] for r in part),sum(r['fall'] for r in part),[(k,round(np.median([r[k] for r in part if r.get(k)!=None]),3)) for k in ['cruise_cm','steady_cm','cadence','cruise_speed','sway_cm','backtrack_cm']])
