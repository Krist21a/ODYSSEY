from lab import *
from terrain_task import score as basic

def cases(rng,it,count,valid):
    batch=[]
    for j in range(count):
        seed=int(rng.integers(373000,384000) if valid else rng.integers(390000,420000))
        if valid:
            kind=['riser','riser','riser','gap','gap','sill','sill','shards','lane','high','high','shards'][j]
            v=[.186,.20,.214][j%3]
            n=315
        else:
            kind=['riser','gap','shards' if it%2 else 'sill','lane'][j]
            if it%4==1 and j==1:kind='high'
            v=float(rng.uniform(.178,.216))
            n=238
        batch.append(case(seed,v,0.,(),n,23,50 if valid else 31,mu=float(rng.uniform(.44,.76)),terrain=kind))
    return batch

def score(r,s):
    target=(s['b']-s['a'])*DT*s['v']
    t=r[0];err=t[-1,0]-t[0,0]-target
    return basic(r,s)+1.95*np.exp(-10*abs(err)-5*abs(t[-1,1]))+1.15*np.exp(-9*abs(t[-1,1])-3*abs(t[-1,3]))-min(2.,7*t[:,9].sum())
