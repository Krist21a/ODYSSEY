"""Training and development sequences only. All candidates share each generation's draws."""
from sim18 import *
from measures import summarize
def cases(rng,it,count,valid=False):
    batch=[]
    for j in range(count):
        k=j%12 if valid else (it*3+j*5)%12
        s=int(rng.integers(2450000,2490000) if valid else rng.integers(2350000,2430000))
        sign=1. if k%2 else -1.
        v=float(rng.uniform(.161,.254));w=float(rng.uniform(.135,.255))*sign
        n=int(rng.integers(88,108) if valid else rng.integers(63,84))
        pulses=[]
        parts=[(n,v,w if k%3==2 else 0.),(n+14,v*.92,w if k%3!=2 else 0.)]
        if k in (2,4,9,10):parts.insert(1,(63 if valid else 57,0.,0.))
        if k in (4,6,8,11):parts.append((n-11,.22,-w))
        if k in (3,9,11) and it>=5:pulses=[(n+33,float(rng.uniform(3.1,5.6)),float(rng.uniform(-165.,165.)))]
        spec=motion(s,parts,pulses,float(rng.uniform(.405,.81)),25,85 if valid else 72)
        cues=[];start=int(rng.integers(18,43));end=spec['b']+int(rng.integers(-23,19))
        if k!=11:
            order=rng.permutation(np.arange(1,8))
            if k==6:order[1]=0
            for c in order:
                j=min(end,start+int(rng.integers(43 if k==8 else 60,61 if k==8 else 92)))
                if start>=end-18:break
                cues.append([start,j,int(c)])
                start=j
        spec['cues']=cues;batch.append(spec)
    return batch
def objective(r):
    s=summarize(r);t=r.t;n=r.n;frac=n/r.s['n']
    miss=s['error_cm']*.01
    if n<52 or r.fall:return -13.+10*frac,miss
    yaw=math.radians(s['yaw_deg']);error=0.01*s['path_mean_cm']
    spin=s['rotation_rms'];tilt=np.sqrt(np.mean(t[30:,4]**2))
    unsteady=min(1.,t[-10:,10].mean())
    mask=(r.cues>0)|(np.abs(r.human).max(1)>.06)
    if mask.any():tracking=np.sqrt(np.mean((r.q[:,19:]-STAND[12:]-r.human)[mask]**2))
    else:tracking=0.
    accel=np.diff(r.u[23:,18:],axis=0)/DT
    rough=np.sqrt(np.mean(np.diff(accel,axis=0)**2))/DT
    leg=np.sqrt(np.mean(np.diff(r.u[23:,6:18],axis=0)**2))/DT
    rate=np.percentile(np.abs(r.u[23:,21:]),99.8)
    gain=(5.+1.15*s['stopped']+.73*s['pause_ok']+.42*s['precise']+1.55*math.exp(-miss/.046)+1.31*math.exp(-miss/.143)
        +.88*math.exp(-yaw/.15)+1.77*math.exp(-error/.084)-1.28*min(miss,.52)
        -11.*tilt-.98*spin-.023*leg-1.6*t[:,9].sum()-.49*unsteady
        -12.5*tracking-.00117*rough-.047*rate-.37*max(0.,s['peak_deg']-8.)**.5)
    return gain,miss
