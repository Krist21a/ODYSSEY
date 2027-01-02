"""Shared physical measurements, independent of the controller."""
from sim19 import *
def support(r):
    n=r.n;t=r.t;cmd=r.cmd[:n+1]
    go=cmd[:,0]>.05
    # Start after 0.44 s in each walking bout and restrict to uninterrupted motion.
    active=go & (np.convolve(go.astype(int),np.ones(23),'full')[:n+1]==23)
    yaw=t[:,3];co=np.cos(yaw);si=np.sin(yaw)
    mid=r.ft[:,:,:2].mean(axis=1)
    def lateral(x):
        vec=x[:,:2]-mid
        return vec[:,1]*co-vec[:,0]*si
    hip=lateral(t);com=lateral(r.com)
    load=r.ct[:,0].astype(float)-r.ct[:,1].astype(float)
    single=active & (load!=0)
    e=landing_events(r)
    if len(e):e=e[go[e[:,0]]]
    # Use adjacent opposite foot landings. Measure across held ground contacts, not speed/cadence.
    if len(e)>1:
        first,side=e[:-1].T;last,other=e[1:].T
        gaps=np.cumsum(~go)
        ok=(other!=side)&((last-first)>=6)&((last-first)<=55)&(gaps[first]==gaps[last])
        first=first[ok];last=last[ok]
        dx=r.ft[last,other[ok],:2]-r.ft[first,side[ok],:2]
        a=.5*(yaw[first]+yaw[last]);sep=dx[:,0]*np.cos(a)+dx[:,1]*np.sin(a)
        widths=dx[:,1]*np.cos(a)-dx[:,0]*np.sin(a)
        times=(last-first)*DT
    else:sep=widths=times=np.array([])
    def stat(x,sel,f=np.mean,d=0.):return float(f(x[sel])) if sel.any() else d
    def amp(x):
        if not active.any():return 0.
        hi,lo=np.percentile(x[active],[95,5])
        return .5*(hi-lo)
    heels=r.heeltoe[:,:,0];toes=r.heeltoe[:,:,1]
    # Four small contact spheres per rigid foot. Positive differential means heel is lower.
    entry=(toes-heels)[e[:,0],e[:,1]] if len(e) else np.array([])
    off=np.argwhere(r.ct[:-1] & ~r.ct[1:] & go[:-1,None])
    leave=(heels-toes)[off[:,0],off[:,1]] if len(off) else np.array([])
    return dict(advance_cm=float(np.median(sep)*100) if len(sep) else None,
        step_events=len(sep),width_cm=float(np.median(abs(widths))*100) if len(sep) else None,
        period_s=float(np.median(times)) if len(times) else None,
        period_cv=float(times.std()/times.mean()) if len(times)>1 else None,
        short_fraction=float(np.mean(sep<.075)) if len(sep) else None,
        com_transfer_cm=stat(com*load,single)*100,hip_transfer_cm=stat(hip*load,single)*100,
        com_amplitude_cm=amp(com)*100,hip_amplitude_cm=amp(hip)*100,
        correct_side=stat((com*load>0).astype(float),single),
        double_support=stat(r.ct.all(1),active),single_support=stat(single,active),
        heel_gap_mm=float(entry.mean()*1000) if len(entry) else None,
        toe_gap_mm=float(leave.mean()*1000) if len(leave) else None,
        heel_first=float(np.mean(entry>.002)) if len(entry) else None,
        toe_last=float(np.mean(leave>.002)) if len(leave) else None,
        speed_target=stat(cmd[:,0],active),body_osc_cm=stat(t[:,2],active,np.std)*100,
        speed_rmse=stat((t[:,5]*co+t[:,6]*si-cmd[:,0])**2,active)**.5,
        commanded_step_s=stat(r.timing[:,0],active))
