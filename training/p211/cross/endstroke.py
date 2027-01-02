from transferprep import *
from combined import rollout,report
from taper import taper
from guard211 import run211guard
from p211.cross.audit import check
MARGIN=.005
def controlled(c,src,dest=None,ref=None):
    r=taper(c,src,ref,dest,MARGIN)
    if dest:
        with np.load(dest) as z:data=dict(z)
        r.update(method='P211_taper',margin_m=MARGIN)
        data.update(policy='P211_taper',result=json.dumps(r,default=a5.serial))
        np.savez_compressed(dest,**data)
    return r
def make_eval(job):
    c,base=job
    folder=EXTRA/'base' if base else EXTRA
    def makepath(c):return folder/f"{c['seed']}_{c['condition']}.npz"
    go=types.FunctionType(rollout.__code__,dict(rollout.__globals__,FINAL5=EXTRA,trace=makepath,run211guard=run211guard if base else controlled))
    r=go(c)
    if r['arrival']:
        audit=types.FunctionType(check.__code__,dict(check.__globals__,FINAL5=folder))
        r.update(steps2=audit(r))
    return r
if __name__=='__main__':
    (EXTRA/'base').mkdir(exist_ok=True)
    a5.put(EXTRA/'frozen.json',dict(margin_m=MARGIN,code=a5.sha(Path(__file__)),taper=a5.sha(X5/'taper.py'),calibration=a5.sha(X5/'taper_pilot.json')))
    groups=[[],[]]
    with ProcessPoolExecutor(9) as pool:
        for i,r in enumerate(pool.map(make_eval,[(c,b) for c in cases_new() for b in (False,True)])):
            groups[i%2].append(r)
            if i%14==13:print(i+1,r['seed'],flush=True)
    for base,rows in enumerate(groups):
        folder=EXTRA/'base' if base else EXTRA
        a5.put(folder/'results.json',rows)
        types.FunctionType(report.__code__,dict(report.__globals__,FINAL5=folder))(rows)
        print('reintegrated',sum(r.get('steps2',0) for r in rows))
