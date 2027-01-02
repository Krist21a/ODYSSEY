"""Development-only branch selection. No evaluation scenario used here."""
from core111 import *
from trials111 import trials,train_panel,stress
from student111 import INIT,Plain,Controller
from fit110 import quality

def candidates():
    g=R/'coord'
    best=np.load(g/'best.npy');center=np.load(g/'mean.npy')
    return {'initial':INIT,'best':best,'center':center,'blend':.5*(best+center),'distilled':None}
def review(job):
    label,p,s=job
    r=rollout(s,Plain if p is None else Controller,p)
    m=summarize(r);val,err=quality(r)
    t=s['pulses'][0][0]
    if not r.fall:
        a=r.q[:,19:]-STAND[12:]-r.human
        post=np.sqrt(np.mean(a[t+45:t+93]**2))*180/math.pi
        val-=.40*post
    else:post=None
    return dict(m,name=label,score=val,rejoin_deg=post)
def choose(n):
    dev=list(train_panel());weights=candidates()
    assert len(dev)==54
    results={}
    group=R/'selection';save(group/'examples.json',dev)
    with ProcessPoolExecutor(n) as pool:
        for label,p in weights.items():
            rows=list(pool.map(review,[(label,p,s) for _,s in dev]))
            save(group/(label+'.json'),rows)
            a=sum(r['alive'] for r in rows);b=sum(r['precise'] for r in rows)
            post=np.median([r['rejoin_deg'] for r in rows if r['alive']])
            c=np.mean([r['score'] for r in rows])
            results[label]=dict(alive=a,precise=b,score=c,rejoin=post,rank=3*a+1.2*b+c-.25*post)
            print(label,results[label],flush=True)
    # A distinct whole-body response is required for this experimental arm.
    # Keep the pure student as a separately reported ablation.
    pick=max((k for k,z in weights.items() if z is not None),key=lambda k:results[k]['rank'])
    assert not (R/'final.npz').exists()
    np.savez(R/'final.npz',coordination=weights[pick],label=pick,student=digest(R/'student.npz'))
    plans=list(trials())
    assert len(plans)==len({s['seed'] for _,_,s in plans})==257
    save(DEST/'specs.json',plans);save(DEST/'stress_specs.json',list(stress()))
    files=[P/f for f in ('core111.py','trials111.py','choose111.py','gather111.py','distill111.py','tune111.py','release111.py','student111.py','signals111.py',
       'run/lessons.jsonl','run/student.npz','run/final.npz','run/coord/state.npz','run/eval/specs.json','run/eval/stress_specs.json')]
    deps=[HOME/f for f in ('run/final.npz','landing110.py','preview110.py','release110.py','diagnostics/paired.py','observer110.py')]
    hashes={x.relative_to(TRAIN).as_posix():digest(x) for x in files+deps}
    save(R/'freeze.json',dict(selected=pick,ranks=results,hashes=hashes))
    print('selected',pick,digest(R/'final.npz'))
if __name__=='__main__':choose(int(sys.argv[1]))
