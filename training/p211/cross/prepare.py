"""Cross-gait generalization: independently calibrated nominal motion for every trial seed."""
from pathlib import Path
import sys,json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
X5=Path(__file__).resolve().parent
D5=X5.parents[1]
sys.path[:0]=[str(D5/'p205'),str(D5/'p211')]
import evaluate205 as a5
import collect211 as b5
def items():
    for i in range(2521500,2521508):
        c=b5.nominal(i)
        rng=np.random.default_rng(i)
        for name,d,f in [('normal',(.7,1.5),(.6,2.)),('tight',(2.,3.5),(4.,7.)),('friction',(1.,2.),(14.,20.)),('damping',(6.,8.),(1.,3.)),('locked',(.8,1.5),(.6,1.8)),('overload',(20.,27.),(55.,70.)),('ood',(5.,6.5),(10.,13.5))]:
            yield 'P205',dict(c,split='cross',condition=name,locked=name=='locked',damping=float(rng.uniform(*d)),friction=float(rng.uniform(*f)))
    for i in range(2510500,2510504):
        for name,f,d in [('normal',1.,1.),('tight',6.,3.),('locked',1.,1.)]:
            yield 'P204',dict(b5.nominal(i),condition=name,split='cross',friction=f,damping=d,locked=name=='locked')
def source(gait,i):
    if gait=='P204':return D5/'p210/cross/traces'/f'{i}_P204_normal_old.npz'
    return X5/'source'/f'{i}.npz'
def norm(i):return X5/'source'/f'{i}.npy'
def make(job):
    gait,c=job;i=c['seed'];src=source(gait,i)
    if not src.is_file():
        assert gait=='P205'
        a5.run205(b5.nominal(i),a5.locked(),dest=src)
    with np.load(src) as a:r=json.loads(str(a['result']))
    row=dict(seed=i,gait=gait,success=r['success'],source=a5.sha(src),hash=r['hash'],cruise=r['cruise'],fall=r['fall'],error=r['position_error'])
    if r['success']:
        ref=b5.reference(src);np.save(norm(i),ref)
        row.update(frames=len(ref),reference=a5.sha(norm(i)))
    return row
if __name__=='__main__':
    (X5/'source').mkdir(exist_ok=True)
    a5.put(X5/'cases.json',dict(items=list(items()),gait=a5.sha(a5.R5/'frozen.npz')))
    with ProcessPoolExecutor(3) as pool:
        rows=[]
        for r in pool.map(make,[(g,c) for g,c in items() if c['condition']=='normal']):
            print(r['seed'],r['success'],r.get('frames'),flush=True);rows.append(r)
            a5.put(X5/'source.json',rows)
