"""Paired test with exact branch reuse for identical actions and identical prefixes."""
from trial import *
import argparse
def one(c):
    st=time.perf_counter();name=f"{c['seed']}_{c['condition']}"
    path=R/'test'/f'{name}.json'
    if path.exists():return name
    a=Sim(c,template(c['seed']));trial={};cache={};samples={}
    for method in ('active','passive','fixed','oracle','assisted'):
        branch,meta=decide(a,method)
        key=meta['stage'],meta['action']
        samples[method]=features(branch)
        if key not in cache:
            r=finish_trial(branch,meta)
            cache[key]=r
        else:r=dict(cache[key],**meta)
        trial[method]=r
        if method=='active' and (r['tripped'] or (not r['success'] and oracle(c)!=4) or r['peak']>15):
            d=R/'fail'/f"{name}.npz"
            # Retain the first failure per condition/seed group; every trial has a replay recipe.
            if c['seed']<2510306:finish_trial(*decide(a,method),dest=d)
    np.savez_compressed(path.with_suffix('.npz'),**samples)
    put(path,dict(case=c,methods=trial,timing=time.perf_counter()-st,branches=len(cache)))
    return name
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=20)
    p.add_argument('--jobs',type=int,default=5);z=p.parse_args()
    (R/'test').mkdir(exist_ok=True)
    jobs=[c for c in cases('test') if 2510300+z.start<=c['seed']<2510300+z.end]
    with ProcessPoolExecutor(z.jobs) as ex:
        for i,name in enumerate(ex.map(one,jobs)):
            with open(R/f'test_{z.start}.log','a') as f:print(i+1,name,file=f)
            if i%7==6:print(i+1,name,flush=True)
