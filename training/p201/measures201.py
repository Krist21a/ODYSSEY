import numpy as np,math
def filt(x,n=7):
    y=np.pad(x,((n//2,n//2),(0,0)),mode='edge')
    y=np.vstack([np.zeros((1,x.shape[1])),y]).cumsum(0)
    return (y[n:]-y[:-n])/n
def metrics(a,r):
    q=a['qpos'];w=a['wrists'][:,1];t=a['time'];feet=a['feet'].mean(2);ct=a['contact'].any(2)
    stop=r['approach_done'] or t[-1]
    mid=(t>1.0)&(t<stop-.75)
    rise=w[:,2]-q[:,2]
    ready=rise>np.median(rise[mid])+.055
    sustained=np.convolve(ready.astype(int),np.ones(10),mode='valid')==10
    hit=np.flatnonzero(sustained & (t[:len(sustained)]>max(0.,stop-1.6)))
    onset=t[hit[0]] if len(hit) else t[-1]
    sp=np.linalg.norm(filt(a['qvel'][:,:2],9),axis=1)
    still=np.convolve((sp<.075).astype(int),np.ones(15),mode='valid')==15
    ss=np.flatnonzero(still&(t[:len(still)]>stop-.58))
    rest=t[ss[0]] if len(ss) else t[-1]
    steps=[]
    for side in [0,1]:
        last=0
        for i in range(1,len(t)):
            if ct[i,side]:
                if i-last>=5 and t[i]<stop+1. and t[i]>.65:
                    steps.append([float(t[i]),float(feet[i,side,0]-feet[i,1-side,0]),side])
                last=i
    steps.sort()
    stride=[s for i,s,k in steps if 1.<i<stop-.75]
    sel=(t>stop-1.4)&(t<stop+1.4)
    u=filt(filt(a['qvel'][:,6:],7),7)
    jerk=np.diff(u,2,axis=0)/.0004
    seg=jerk[sel[1:-1]]
    def rms(x):return float(np.sqrt(np.mean(x**2))) if x.size else 10000.
    weight=a['com'][:,1]-feet[:,:,1].mean(1)
    lag=0
    for j in range(1,len(t)):
        if sel[j] and sp[j]<.075 and np.linalg.norm(w[j]-w[j-1])<.0009:lag+=1
    trace=a.get('signals',None)
    return dict(steps_log=steps,step_cm=100*np.median(stride) if stride else 0.,
        count=len(steps),short=sum(s<.09 for i,s,k in steps),cadence=60/np.median(np.diff([i for i,s,k in steps if 1.<i<stop-.75])) if len(stride)>=2 else 0.,
        lead=rest-onset,onset=onset,rest=rest,overlap=float(np.sum(ready&(sp>.09)&(t<rest)&sel)*.02),
        idle=.02*lag,jerk=rms(seg),arm_jerk=rms(seg[:,22:]),lat_cm=100*float(np.std(weight[mid])) if mid.any() else 0.,
        lat_acc=rms(np.diff(filt(a['com'],9)[:,1],2)[sel[1:-1]])/.0004,
        valid=float(np.mean(trace[mid[:-1],0])) if trace is not None and mid.any() else 0.)
