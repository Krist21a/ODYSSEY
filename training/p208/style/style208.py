"""Learned temporal style from joint angles only. One trajectory per score call."""
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parent
WIDTHS=np.array([2.,.85,.8,1.1,.95,1.,1.,.6,1.3,.45])
FLOOR=np.array([.15,.12,.085,.04,.036,.045,.022,.04,.14,.10])

def descriptor(q):
    # Signed bilateral contrasts. Positive leg spread for left ankle forward.
    a=q.T
    return np.stack([a[6]-a[0]+.5*(a[9]-a[3]),a[3]-a[9],a[4]-a[10],
            .5*(a[1]+a[7]),.5*(a[5]+a[11]),a[12],a[13],.5*(a[2]+a[8]),
            a[15]-a[22],a[18]-a[25]],axis=1)

def temporal(q):
    z=descriptor(q)
    t=np.arange(len(z))
    z4=z[np.maximum(0,t-4)]
    z10=z[np.maximum(0,t-10)]
    z17=z[np.maximum(0,t-17)]
    return np.concatenate([z,(z-z4)/.08,z10,z17],axis=1)

def fit(cycles,period):
    # Kinematic half-cycle reflection in signed descriptor space.
    records=[]
    n=len(cycles[0]);phase=np.arange(n)
    for cycle in cycles:
        # Evaluate densely at each phase without aliasing the 50 Hz lags.
        z=descriptor(cycle)
        def lag(off):
            u=(phase-off*n/(50*period))%n
            i=u.astype(int);r=(u-i)[:,None]
            return (1.-r)*z[i]+r*z[(i+1)%n]
        x=np.concatenate([z,(z-lag(4))/.08,lag(10),lag(17)],axis=1)
        records.extend([x,-np.roll(x,n//2,axis=0)])
    x=np.asarray(records)
    scale=np.maximum(np.tile(FLOOR,4)*np.repeat([1.,6.,1.,1.],10),x.reshape(-1,x.shape[-1]).std(0))
    # Estimate phase-conditional means with a circular kernel, then pool residual covariance.
    k=np.minimum(phase,n-phase)
    g=np.exp(-.5*(k/(.021*n))**2);g/=g.sum()
    centers=np.fft.irfft(np.fft.rfft(x.mean(0),axis=0)*np.fft.rfft(g)[:,None],axis=0,n=n)
    residual=((x-centers)/scale).reshape(-1,x.shape[-1])
    cov=np.cov(residual,rowvar=False)
    a,V=np.linalg.eigh(.65*cov+np.eye(len(scale))*.75)
    weights=np.sqrt(np.tile(WIDTHS,4)*np.repeat([1.45,.85,1.,.7],10))
    transform=((weights/scale)[:,None]*V)/np.sqrt(a)
    return dict(transform=transform,centers=centers[::n//64],scale=scale,cov=cov)

class Style:
    def __init__(self,weights=None):
        if weights is None:
            with np.load(D/'weights.npz',allow_pickle=False) as f:
                weights=dict(f)
        self.proj=weights['transform']
        self.ref=weights['centers']@self.proj
        self.const=np.sum(self.ref**2,axis=1)
    def score(self,q):
        q=np.asarray(q,dtype=float)
        if q.ndim!=2 or q.shape[1]!=29 or not np.isfinite(q).all():
            raise ValueError('expected one finite (T,29) trajectory in XML joint order')
        if not len(q):return np.empty(0)
        f=temporal(q)@self.proj
        d2=np.maximum(0,(np.sum(f*f,axis=1)[:,None]-2*f@self.ref.T+self.const)/f.shape[1])
        # Soft phase posterior. No policy phase or look-ahead is consumed.
        w=np.exp(-10.*(d2-d2.min(axis=1,keepdims=True)))
        err=(w*d2).sum(1)/w.sum(1)
        # A motionless mean pose has nonzero density: gate only near-static windows.
        legs=descriptor(q)[:,:2]
        h=np.cumsum(np.vstack((np.zeros(4),np.column_stack((legs,legs**2)))),axis=0)
        t=np.arange(1,len(legs)+1)
        mean=(h[1:]-h[np.maximum(0,t-18)])/np.minimum(t,18)[:,None]
        var=np.maximum(0.,mean[:,2:]-mean[:,:2]**2).sum(1)
        gate=1.-np.exp(-var/.0049)
        return np.exp(-1.2*err)*gate
