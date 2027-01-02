"""Long interrupted motion sequences for the second round of full-body training."""
from practice import cases as basics,objective as starter
from sim18 import *
from measures import summarize
from actor18 import SCALE as PREV
INIT=np.load(RUN/'mimic1/best.npy')
SCALE=PREV.copy()
SCALE[[0,1,2,3,12,13,14,15,17,18,20]]*=.53
def cases(rng,it,count,valid=False):
    batch=[]
    for j in range(count):
        k=(j if valid else it*3+j*7)%14
        s=int(rng.integers(2700000,2710000) if valid else rng.integers(2620000,2680000))
        sign=1. if k%2 else -1.
        v=float(rng.uniform(.166,.25));w=float(rng.uniform(.162,.277))*sign
        n=int(rng.integers(78,99) if valid else rng.integers(67,92))
        parts=[(n,v,0. if k%3==0 else w),(n+24,v*.93,-w if k%3 else w)]
        if k in (2,4,5,7,8,11,13):parts.insert(1,(72 if valid else 64,0.,0.))
        if k in (0,3,4,8,9,10,12):parts.append((n-13,.215,0. if k%3 else -w))
        pulses=[(n+42,float(rng.uniform(3.35,5.1)),float(rng.uniform(-175.,175.)))] if k in (9,10) else []
        spec=motion(s,parts,pulses,float(rng.uniform(.42,.809)),25,98 if valid else 83)
        cues=[];start=int(rng.integers(24,50));end=spec['b']+int(rng.integers(-2,27))
        order=rng.permutation(np.arange(1,8))
        if k%4==0:order[1]=0
        if k!=12:
            for c in order:
                j=min(end,start+int(rng.integers(52,97)))
                if start>=end-15:break
                cues.append([start,j,int(c)]);start=j
        spec['cues']=cues;batch.append(spec)
    return batch
def objective(r):
    score,miss=starter(r)
    if r.fall:return score,miss
    a=summarize(r);yaw=math.radians(a['yaw_deg']);err=a['path_mean_cm']
    pause=(a['pause_error_cm'] or 0.)
    extra=1.*a['precise']+1.22*math.exp(-yaw/.11)+1.4*math.exp(-miss/.039)+1.25*math.exp(-err/6.5)
    extra+=.58*math.exp(-pause/6.)-.86*min(yaw,.41)-.017*a['path_mean_cm']-.70*min(.36,a['slip_mm']*.001)
    return score+extra,miss
