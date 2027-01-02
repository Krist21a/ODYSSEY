"""Development-only sweep, 2150210..2150215. Runs frozen simulator with alternative clock inputs."""
from pathlib import Path
import json,sys,types
import numpy as np
from concurrent.futures import ProcessPoolExecutor
O=Path(__file__).resolve().parent
T=O.parents[1];sys.path[:0]=[str(T/'p203'),str(T)]
from release203 import policy
import locomotion203 as base
from p203.lab.run203 import write
from p202.lab.metrics import spans


def tick(a,r):
    q=base.metrics(a,r)
    t=a['time']; s=r.get('approach_done') or t[-1]
    mask=(t>1.)&(t<s-.75)
    f=a['contact'].any(axis=2)
    durations=[]
    for side in [0,1]:
        for b,e in spans(f[:,side]&~f[:,1-side]):
            if mask[b] and mask[e-1] and e-b>=5:durations.append((e-b)*20)
    c=[z for z in q['steps_log'] if 1.<z[0]<s-.75]
    intervals=[y[0]-x[0] for x,y in zip(c,c[1:]) if x[2]!=y[2] and y[0]-x[0]>.19]
    q['ss_ms']=float(np.median(durations)) if durations else None
    q['spm']=60/float(np.median(intervals)) if intervals else None
    q['gap_cm']=float(100*np.median([x[1] for x in c])) if c else None
    return q

# The wrapper adds kinematic diagnostics. No policy, state or actuator changes.
loop=types.FunctionType(base.loop203.__code__,dict(base.loop203.__globals__,metrics=tick),argdefs=base.loop203.__defaults__)
trial=types.FunctionType(base.run203.__code__,dict(base.run203.__globals__,loop203=loop),argdefs=base.run203.__defaults__)
sweep={'baseline':{},'minus_one':{8:-1.},'minus_two':{8:-2.},'arc':{13:.12},'arc2':{13:.19},'half':{8:-.5}}
def test(job):
    name,i,full=job
    assert i in range(2150210,2150216)
    c=base.scenario(i,'regular')
    p=policy().copy()
    for j,v in sweep[name].items():p[j]+=v
    r=trial(c,p,dry=not full)
    return dict(label=name,full=full,dist=c['dist'],**{k:r.get(k) for k in 'seed arrival success fall cruise spm gap_cm steady_cm ss_ms post sway_cm extra slip_mm position_error err steps duration hash'.split()})


def run(labels,seeds,save,full=False):
    rows=[]
    with ProcessPoolExecutor(2) as pool:
        for r in pool.map(test,[(k,i,full) for i in seeds for k in labels]):
            print(r['label'],r['seed'],r['arrival'],r['fall'],[round(r[k] or 0,3) for k in ['cruise','spm','gap_cm','ss_ms','slip_mm','position_error']],flush=True)
            rows.append(r);write(O/'dev'/save,dict(protocol={k:sweep[k] for k in labels},rows=rows))
if __name__=='__main__':run(list(sweep),range(2150210,2150216),'clock.json')
