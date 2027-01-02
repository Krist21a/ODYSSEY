"""New paired gait x lever tests, separated from both selections."""
from pathlib import Path
import sys
X=Path(__file__).resolve().parent
sys.path[:0]=[str(X.parents[1]/'p204'),str(X.parent)]
import control204 as a
import base210 as b
import numpy as np,json
from concurrent.futures import ProcessPoolExecutor
def tasks():
    for seed in range(2510500,2510504):
        for gait in ('P203','P204'):
            for name,f,d in [('normal',1.,1.),('tight',6.,3.),('locked',1.,1.)]:
                c=dict(b.nominal(seed),condition=name,split='cross',friction=f,damping=d,locked=name=='locked')
                yield gait,c
def path4(gait,c,m='old',template=False):
    name='normal' if template else c['condition']
    return X/'traces'/f"{c['seed']}_{gait}_{name}_{m}.npz"
def baseline(job):
    gait,c=job;dest=path4(gait,c)
    if dest.is_file():
        with np.load(dest) as z:
            assert json.loads(str(z['scenario']))==c
            r=json.loads(str(z['result']))
    elif gait=='P203':r=b.legacy(c,dest=dest)
    else:
        old=a.load_world;a.load_world=b.config
        try:r=a.run204(c,dest=dest)
        finally:a.load_world=old
    return dict(seed=c['seed'],condition=c['condition'],gait=gait,operator='old',peak=r['lever_peak_N'],impulse=r['impulse_l'],
        success=r['success'],power=r['power'],clear=r['cleared'],stable=r['stable'],fall=r['fall'],contact=r['touched'],duration=r['duration'],cruise=r['cruise'],sha=a.sha(dest))
def old():
    (X/'traces').mkdir(parents=True,exist_ok=True)
    a.put(X/'cases.json',dict(cases=list(tasks()),prior=a.sha(a.Z/'frozen.npz'),new=a.sha(a.R4/'frozen.npz')))
    rows=[]
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(baseline,tasks()):
            rows.append(r);a.put(X/'old.json',rows)
            print(r['seed'],r['gait'],r['condition'],r['success'],r['peak'],flush=True)
if __name__=='__main__':old()
