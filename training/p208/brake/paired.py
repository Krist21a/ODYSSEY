"""Pairwise differences by independent reset. Diagnostic estimates, not confirmatory p-values."""
from pathlib import Path
import numpy as np
import json
H=Path(__file__).resolve().parent
rows=json.loads((H/'check.json').read_text())['rows']
a,b=rows[0::2],rows[1::2]
assert len(a)==len(b)==60
assert all(x['start']==y['start'] and x['seed']==y['seed'] for x,y in zip(a,b))
def summarize(pairs):
    rng=np.random.default_rng(208081)
    res={}
    for key in ['success','strict','fall','sway','back','position_error','unload','duration','over20','control_p99']:
        v=np.array([[x[key],y[key]] for x,y in pairs if x[key] is not None and y[key] is not None],float)
        fun=np.mean if key in ['success','strict','fall','unload','over20'] else np.median
        diff=v[:,1]-v[:,0]; idx=rng.integers(0,len(diff),(10000,len(diff)))
        res[key]=dict(n=len(v),unassisted=fun(v[:,0]),preview=fun(v[:,1]),delta=fun(diff),interval=np.quantile(fun(diff[idx],axis=1),[.025,.975]).tolist())
    return res
out={str(d):summarize([(x,y) for x,y in zip(a,b) if d==0 or x['dist']==d]) for d in [0,4,8]}
(H/'paired.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print(json.dumps(out['0'],indent=2))
