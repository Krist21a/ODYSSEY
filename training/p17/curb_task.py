from lab import *
from scores import stats
def cases(rng,it,count,valid):
    batch=[]
    for j in range(count):
        seed=int(rng.integers(421000,436000) if valid else rng.integers(440000,461000))
        if valid:
            kind=['riser','riser','riser','riser','high','high','high','gap','gap','sill','shards','lane'][j]
            v=[.184,.195,.206,.210][j%4];n=321
        else:
            kind=['riser','high' if it%3 else 'riser',['gap','shards','lane','sill'][it%4]][j]
            v=float(rng.uniform(.181,.211));n=268
        batch.append(case(seed,v,0.,[],n,25,55 if valid else 44,mu=float(rng.uniform(.44,.78)),terrain=kind))
    return batch
def score(r,s):
    d=stats(r,s);t=r[0]
    finish=d['rear_x']>.63
    return (2.0*d['success']+2.*d['stop']+3.*d['survival']+2.8*min(1.,max(0.,d['rear_x'])/.73)+
            3.*finish+1.2*np.exp(-6*abs(d['y'])-.05*d['yaw_error_deg'])+.7*np.exp(-5*d['miss_m'])-
            2*d['unsafe_contact']-.002*d['slip_mm']+.9*(len(t)-1)/s['n'])
