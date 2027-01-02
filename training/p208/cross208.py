"""Paired 20 m comparison against the same 100 fresh Balance cases."""
from eval208 import *
def run_pair():
    reference=data(O/'Balance_2186000.json')
    assert len(reference)==100
    cs=[case(r['seed'],.405,20.) for r in reference]
    dest=O/'cross.json';rows=data(dest) if dest.exists() else []
    with ProcessPoolExecutor(8) as ex:
        for row in ex.map(task,[('New',c,False) for c in cs[len(rows):]]):
            rows.append(row);put(dest,rows)
            if len(rows)%20==0:print(len(rows),summary(rows),flush=True)
    rng=np.random.default_rng(208)
    out={}
    assert [r['seed'] for r in rows]==[r['seed'] for r in reference]
    for k in ['success','fall','cruise','gap','score_style']:
        a=np.array([r[k] for r in rows],float);b=np.array([r[k] for r in reference],float)
        agg=np.mean if k in ('success','fall') else np.median
        out[k]=dict(primary=agg(a),balance=agg(b),paired_diff=agg(b-a),ci95=np.percentile(agg(rng.choice(b-a,size=(10000,len(a))),axis=1),[2.5,97.5]))
    put(O/'cross_stats.json',dict(metrics=out,new=summary(rows),balance=summary(reference)))
if __name__=='__main__':run_pair()
