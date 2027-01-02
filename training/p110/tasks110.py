"""Disjoint scenario ranges for optimization, selection and final reporting."""
from common110 import *

def training(rng,it,count,valid=False,phase='capture'):
    out=[]
    for j in range(count):
        z=j if valid else j+it*count
        seed=int(rng.integers(5310000,5320000) if valid else rng.integers(5010000,5270000))
        n=int(rng.integers(159,198) if valid else rng.integers(130,155))
        v=float(rng.uniform(.17,.27)); w=float(rng.uniform(.115,.262))*(-1 if z%4==1 else 1) if z%4<2 else 0.
        t=int(rng.integers(57,n-13))
        if z%6==5:t=n+26+int(rng.integers(-10,6))
        mag=rng.uniform(4.5,8.95)
        # Deliberately expose both sides of the weight transfer.
        direction=(90 if z%2 else -90)+rng.uniform(-34,34)+math.degrees(w*(t-25)*DT) if z%6<3 else rng.uniform(-180,180)
        if phase=='late':t=int(rng.integers(54,n-17));mag=rng.uniform(4.,8.65)
        s=motion(seed,[(n,v,w)],[(t,mag,direction)],float(rng.uniform(.39,.815)),25,94 if valid else 78)
        if z%4!=2:
            a,b,c=map(int,rng.permutation(np.arange(1,8))[:3])
            s['cues']=[[27,85,a],[85,147,b],[147,s['b']+12,c]]
        out.append(s)
    return out
def panel(base,number):
    for j in range(number):
        seed=base+j
        rng=np.random.default_rng(seed+319)
        v=float(rng.uniform(.162,.264));n=int(rng.integers(169,217))
        w=float(rng.uniform(.13,.265))*(-1 if j%4==1 else 1) if j%4<2 else 0.
        label=['walk','turn_gesture','brake','continue','change','continue'][j%6]
        t=int(rng.integers(64,134))
        if label=='brake':t=n+25+int(rng.integers(-9,9))
        else:n=t+int(rng.integers(134,185))
        seg=[(n,v,w)]
        if label in ('turn_gesture','continue','change'):
            seg=[(t+55,v,w),(n-t-55,float(rng.uniform(.177,.263)),float(rng.choice([-.18,.195,0.])))]
        s=motion(seed,seg,[(t,float(rng.uniform(3.8,8.8)),float(rng.uniform(-180.,180.)))],float(rng.uniform(.402,.82)),25,104)
        if label not in ('walk','brake'):
            a,b,c=map(int,rng.permutation(np.arange(1,8))[:3])
            z=t+int(rng.integers(84,106) if label=='continue' else rng.integers(8,36))
            r=max(t-39,35)
            s['cues']=[[27,r,a],[r,z,b],[z,s['b']+8,c]]
        yield label,s
