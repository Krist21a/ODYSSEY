"""P208 screen. Frozen P206, P207 and P207-match0. Separate worker pools by family."""
from pathlib import Path
import os,sys,json,time
from concurrent.futures import ProcessPoolExecutor
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path.insert(0,str(T/'p207'))
from core207 import case,put
CASES=[case(i,.405,4. if i<2188010 else 8.) for i in range(2188000,2188020)]
def trial(arg):
    tag,c=arg
    target=O/'traces'/f"{c['seed']}_{tag}.npz"
    if not target.exists():
        tmp=target.with_suffix('.partial.npz')
        if tag=='P206':
            sys.path.insert(0,str(T/'p206'))
            from pilot206 import run206
            run206(c,dest=tmp)
        else:
            from eval207 import deterministic
            deterministic(c,dict(P207='frozen',Mild='match0')[tag],tmp)
        tmp.replace(target)
    with np.load(target) as z:
        row=json.loads(str(z['result']))
        cfg=json.loads(str(z['scenario']))
        for k,v in c.items(): assert cfg[k]==v,(k,v,cfg)
    return dict(tag=tag,**{k:row[k] for k in ('seed','steps','success','fall','travel','cruise','hash')})
if __name__=='__main__':
    (O/'traces').mkdir(exist_ok=True,parents=True)
    put(O/'grid.json',CASES)
    t=time.perf_counter()
    for tags in (['P206'],['P207','Mild']):
        with ProcessPoolExecutor(3) as pool:
            for row in pool.map(trial,[(tag,c) for tag in tags for c in CASES]):
                print(round(time.perf_counter()-t,2),row,flush=True)
