from lab import *
from scores import stats
def cases(rng,it,count,valid):
    batch=[]
    for j in range(count):
        seed=int(rng.integers(511000,516000) if valid else rng.integers(495000,508000))
        if valid:
            kind=['riser','riser','riser','riser','high','high','high','riser','riser','sill'][j]
            v=[.186,.195,.204,.194][j%4];n=290
        else:
            kind='riser' if j==0 or it%3==0 else 'high'
            v=float(rng.uniform(.184,.205));n=236
        batch.append(case(seed,v,0.,[],n,24,50 if valid else 41,mu=float(rng.uniform(.46,.75)),terrain=kind))
    return batch
def score(r,s):
    d=stats(r,s);t=r[0]
    x=np.clip(d['rear_x'],0.,.75)/.75
    return float(4*d['success']+1.1*d['stop']+1.6*d['survival']+3*d['crossed']+3*x
           +1.4*np.exp(-6*abs(d['y'])-.06*d['yaw_error_deg'])-3*d['unsafe_contact']
           -.002*d['slip_mm']+1.3*(len(t)-1)/s['n']+.5*min(1,d['x']/.8))
