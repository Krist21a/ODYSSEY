"""Fit the temporal prior and check chronology, independent clip and counterfactuals."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
import json,hashlib,time
from style208 import *

def sample(cycle,period):
    t=np.arange(4*56)/(50*period)*len(cycle)
    i=t.astype(int);r=(t-i)[:,None]
    return (1-r)*cycle[i%len(cycle)]+r*cycle[(i+1)%len(cycle)]

def probes(s,q,rng):
    arms=q.copy();arms[:,15:]=np.roll(q[:,15:],28,axis=0)
    torso=q.copy();torso[:,12:15]*=-1
    lateral=q.copy();lateral[:,[1,7,5,11]]=q[:,[1,7,5,11]].mean(0)
    still=np.broadcast_to(q.mean(0),q.shape)
    tests=dict(normal=q,static=still,reverse=q[::-1],shuffle=q[rng.permutation(len(q))],
                arms_shifted=arms,torso_inverted=torso,flat_transfer=lateral)
    return {k:float(s.score(x)[17:].mean()) for k,x in tests.items()}

def main():
    with np.load(D/'cycles.npz') as a:
        q=a['q'];period=float(a['period'])
    rng=np.random.default_rng(208172)
    subset=Style(fit(q[:2],period))
    val=[probes(subset,sample(c,period),rng) for c in q[2:]]
    assert all(v['normal']>v['shuffle']+.2 and v['normal']>v['static'] for v in val)
    weights=fit(q,period)
    np.savez_compressed(D/'weights.npz',**weights)
    s=Style();test=sample(q[0],period)
    assert s.score(test[:0]).shape==(0,) and np.allclose(s.score(test[:81]),s.score(test)[:81])
    assert np.allclose(s.score(test),Style(weights).score(test))
    info=dict(seed=208172,fit_clip='07_04',diagnostic_clip='07_05',
              clip_validation_before_refit=val,production_fit=['07_04','07_05'],
              production_in_sample=[probes(s,sample(c,period),rng) for c in q],
              sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (D/'cycles.npz',D/'weights.npz')})
    print(json.dumps(info,indent=2))
    (D/'diagnostics.json').write_text(json.dumps(info,indent=2),encoding='utf8')
if __name__=='__main__':main()
