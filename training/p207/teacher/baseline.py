"""Paired frozen P206 reference. Never import or train the P207 controller."""
from pathlib import Path
import sys, os
for var in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[var]='1'
out=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(out.parent/'p206'))
from pilot206 import flatcase,run206,put,ProcessPoolExecutor
def baseline(c):
    target=out/'traces'/f"{c['seed']}_P206.npz"
    if target.exists():return target.name,'exists'
    tmp=target.with_suffix('.partial.npz')
    r=run206(c,dest=tmp)
    tmp.replace(target)
    return target.name,[r[k] for k in ['success','fall','travel','cruise','hash']]
if __name__=='__main__':
    cases=[flatcase(i,4. if i<2176108 else 8.,.405) for i in range(2176100,2176116)]
    cases+=[flatcase(2176200+i,4.,[.38,.405,.426,.448,.60,.80][i//4]) for i in range(24)]
    put(out/'run'/'baseline_cases.json',cases)
    print('Cases ready',len(cases),flush=True)
    with ProcessPoolExecutor(2) as ex:
        for row in ex.map(baseline,cases):print(row,flush=True)
