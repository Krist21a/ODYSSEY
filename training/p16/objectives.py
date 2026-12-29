"""Speed / heading / foot clearance objective on flat ground."""
import numpy as np
from engine import walk

def programs(rng,it,count,valid):
    cases=[]
    for j in range(count):
        seed=int(rng.integers(525000,535000) if valid else rng.integers(485000,520000))
        if valid:
            v,w=[(.16,0),(.225,0),(.185,.34),(.185,-.34),(.0,.38),(.0,-.38),(.12,0),(.205,0)][j%8]
            n=226; stop=40
        else:
            n=min(220,133+(it//8)*19)
            stop=0 if it<11 else int(rng.integers(10,36))
            v=float(rng.uniform(.129,.218))
            w=0.
            if j>0 and it>=4:
                w=((-1)**(it+j))*float(rng.uniform(.265,.42))
                if it>=10 and (it+j*2)%5==0:v=0.
        cases.append(walk(seed,v,w,n,stop,22))
    return cases

def walk_score(run,case):
    t,ct,ft,low,hops,sc,fall,cmd=run
    start,stop,v,w=case['program'][0]
    n=case['horizon']
    k=len(t)-1
    if k<start+13:return -5
    z=t[start:]
    speed=np.diff(z[:,:2],axis=0)
    yaw=z[:-1,3]
    dx=speed[:,0]*np.cos(yaw)+speed[:,1]*np.sin(yaw)
    dy=speed[:,1]*np.cos(yaw)-speed[:,0]*np.sin(yaw)
    T=(stop-start)*.02
    x=dx.sum()-T*v
    theta=z[-1,3]-z[0,3]-w*T
    d=min(stop,k)-start
    lag=22
    upright=np.exp(-75*z[:,4]**2-0.044*z[:,8]**2)
    motion=np.column_stack((dx,dy,np.diff(z[:,3])))
    smooth=(z[lag:,3]-z[:-lag,3])/(.02*lag)
    score=4*(k-start)/(n-start)+(1. if not fall else 0.)+2*upright.sum()/(n-start)
    if len(smooth):
        avg=np.cumsum(motion,axis=0)
        delta=(avg[lag:]-avg[:-lag])/(lag*.02)
        err=(delta[:,0]-cmd[start+lag:k,0])**2+delta[:,1]**2
        score+=1.5*np.exp(-95*err).sum()/(n-start) + .9*np.exp(-5*(delta[:,2]-cmd[start+lag:k,1])**2).sum()/(n-start)
    score+=2.2*np.exp(-6*abs(x)/T)+1.7*np.exp(-3.7*abs(theta)/T)+.75*np.exp(-12*abs(dy.sum())/T)
    score+=2.*min(1.,len(hops)*.275/T)
    score+=min(1.,np.maximum(low[start:,:].max(1),0).sum()/(.008*(n-start)))
    score-=min(3.,12*z[:,9].sum()/T)
    score-=min(1.6,z[:,4].mean()*6.)
    if not fall and n-stop>=28:
        score+=.55*np.exp(-8*z[-6:,12].mean()-.6*z[-6:,8].mean())
    return float(score)
