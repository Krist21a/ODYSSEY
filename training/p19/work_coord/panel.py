"""Compare the base, CMA-ES parameters and two fixed timing variants on development sequences."""
from pathlib import Path
import sys
# Windows workers inherit the parent's import paths. Pin the local module
# ahead of the previous training stages, which also have a train.py.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train import *
def compare(p,s):
    r=simulate(s,p)
    stats=metrics(r)
    k=r.n
    state=r.q[:,22:]-STAND[15:]
    target=r.human[:,3:]
    switches=np.flatnonzero(np.diff(r.cues)!=0)+1
    release=[a for a in switches if r.cues[a]==0]
    span=np.arange(k+1)
    mask=np.zeros(k+1,bool)
    for a in release:mask|=(span>=a)&(span<=a+42)
    upper_rate=float(np.percentile(abs(r.u[mask,21:]),99.8)) if mask.any() else None
    # Estimate lag from relative shifts against the fixed, independently generated reference.
    # It is NOT measured from the start of the operator's cue.
    idx=np.flatnonzero((r.cues!=0)&(span>=9)&(span<=k-9))
    lags=np.arange(-9,10)
    mses=np.array([np.mean((state[idx+i]-target[idx])**2) for i in lags]) if len(idx)>20 else None
    lag=int(20*lags[np.argmin(mses)]) if mses is not None else None
    return dict(zip(KEYS,[float(x) for x in stats]),seed=int(s['seed']),lag_ms=lag,release_rate=upper_rate)
def runone(job):
    return compare(*job)
def summary(data):
    a=assess(np.array([[r[k] for k in KEYS] for r in data]))
    for k in ['lag_ms','release_rate']:
        good=[r[k] for r in data if r[k] is not None and r['alive']]
        a[k]=float(np.median(good)) if good else None
    return a
def main(a):
    dest=HOME/a.name
    dest.mkdir(exist_ok=False)
    cases=scene(a.seed,a.count,True)
    fit=np.load(HOME/'fit/best.npy')
    soft=fit.copy()
    soft[:8]=[1.005,.359,.472,.347,.085,.315,.002,.14]
    balanced=fit.copy()
    balanced[:8]=[1.010,.368,.465,.365,.052,.337,.004,.12]
    balanced[8:]=.73*fit[8:]
    options=dict(p18=None,fit=fit,soft=soft,balanced=balanced)
    (dest/'spec.json').write_text(json.dumps(dict(args=vars(a),cases=cases,parameters={k:None if p is None else p.tolist() for k,p in options.items()}),indent=1))
    scores={};raw={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for key,p in options.items():
            rows=list(pool.map(runone,[(p,s) for s in cases]))
            raw[key]=rows
            m=summary(rows)
            m['panel_score']=float((m['alive']+m['quiet']+2*m['precise'])/len(cases)+
                .26*m['score']-.25*m['pose_deg']-.007*m['arm_jerk']-.004*m['release_jerk']
                -.001*m['waist_jerk']-.001*abs(m['lag_ms'])-.10*m['release_rate'])
            scores[key]=m
            print(key,m,flush=True)
    selected=max((k for k in options if k!='p18'),key=lambda k:scores[k]['panel_score'])
    (dest/'rows.json').write_text(json.dumps(raw,indent=1))
    (dest/'report.json').write_text(json.dumps(dict(summary=scores,selected=selected,steps=sum(m['n'] for m in scores.values())),indent=1))
    np.save(dest/'best.npy',options[selected])
    print('Selected',selected)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('name')
    cli.add_argument('--count',type=int,default=24)
    cli.add_argument('--seed',type=int,default=3108010)
    main(cli.parse_args())
