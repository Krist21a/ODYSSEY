"""Predefined contact segmentation and task metrics. SI unless a suffix states otherwise."""
import math,json,numpy as np

def spans(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)

def first(mask,n,t):
    return next((float(t[i]) for i,j in spans(mask) if j-i>=n),None)

def filt(x,n=5):
    return np.convolve(np.pad(x,(n//2,n//2),mode='edge'),np.ones(n)/n,mode='valid')

def events(a,f,threshold=.02,mindur=.080):
    # Times are interval-end stamps. t2[h] is the first reloaded sample.
    F=f['ground'].sum(2)[:,:,2]/float(f['weight'])
    t2=f['time2']
    foot=a['feet'].mean(2)
    out=[]
    for s in range(2):
        for l,h in spans(F[:,s]<threshold):
            if h-l<round(mindur/.002) or h>=len(t2) or l==0:continue
            i,j=round(l/10),round(h/10)
            dp=(foot[j,s]-foot[i,s])*100
            gap=foot[j,s,0]-foot[j,1-s,0]
            clearance=np.max(np.min(a['feet'][i:j+1,s,:,2]-f['radius'][s],axis=1))
            path=100*np.linalg.norm(foot[i:j+1,s,:2]-foot[i,s,:2],axis=1).max()
            out.append(dict(side='LR'[s],off_s=float(t2[l]),on_s=float(t2[h]),unloaded_ms=int((h-l)*2),
                dx_cm=float(dp[0]),dy_cm=float(dp[1]),gap_cm=float(gap*100),clearance_mm=float(clearance*1e3),
                swing_cm=float(path),zero_contact_ms=int(2*(~f['touch'][l:h,s].any(1)).sum()),
                footstep=bool(dp[0]>=6),low=bool(clearance<.010)))
    return sorted(out,key=lambda e:e['on_s'])

def signature(ev,s,door):
    # Count post-landing re-unload even if the feet remain staggered.
    # A correction prior to a later functional advance must not silently disappear.
    terminal=[e for e in ev if s-1.0<e['on_s']<=door]
    purposeful=[e for e in terminal if e['footstep']]
    anchor=purposeful[-1] if purposeful else None
    first_close=next((e for e in terminal if abs(e['gap_cm'])<=4 and e['footstep']),None)
    later=[e for e in terminal if anchor and e['off_s']>=anchor['on_s']]
    return dict(anchor_s=anchor['on_s'] if anchor else None,
        aligned_s=first_close['on_s'] if first_close else None,
        readjust=len(later) if anchor else None,
        post_aligned=sum(e['off_s']>=first_close['on_s'] for e in terminal) if first_close else None,
        late_count=len(terminal),after_stop=sum(e['on_s']>s for e in terminal),
        small_all=sum(not e['footstep'] for e in terminal),
        low_all=sum(e['low'] for e in terminal),
        terminal_narrow=sum(abs(e['gap_cm'])<9 for e in terminal),
        readjust_cm=sum(math.hypot(e['dx_cm'],e['dy_cm']) for e in later) if anchor else None,
        readjust_dy_cm=sum(abs(e['dy_cm']) for e in later) if anchor else None,
        after_swing_ms=sum(e['unloaded_ms'] for e in later) if anchor else None,
        post_gap_cm=abs(anchor['gap_cm']) if anchor else None,
        clean_end=int(bool(anchor) and not later and not any(not e['footstep'] for e in terminal)),
        last3=','.join(e['side']+'%.1f'%e['dx_cm'] for e in [z for z in ev if z['on_s']<=door][-3:]))
    
def measure(a,f):
    r=json.loads(str(a['result']));c=json.loads(str(a['scenario']));t=a['time']
    s=r['approach_done'];door=r['door_contact'] or t[-1];q=a['qpos'];v=a['qvel']
    w=float(f['weight']);p=f['momentum'];com=a['com'];L=f['angular']
    fz=f['ground'][:,:,:,2].sum(2)
    ground=f['ground'].sum((1,2))
    F=fz[1:].reshape(-1,10,2).mean(1)/w
    N=F.sum(1);left=F[:,0]/np.maximum(N,1e-12)
    residual=(ground+f['cabinet'])[1:];residual[:,2]-=w
    residual=np.diff(p,axis=0)-residual.reshape(-1,10,3).sum(1)*.002
    under=(a['contact'][-50:].any(2)).all(1)
    tilt=2*np.arcsin(np.minimum(1.,np.linalg.norm(q[:,4:6],axis=1)))
    stable=bool(len(q)>50 and tilt[-50:].max()<.15 and under.mean()>=.96 and np.linalg.norm(v[-50:,:2],axis=1).max()<.085 and q[-1,2]>=.58)
    clear=bool(f['palms'][-500:].max()<.1 and a['wrists'][-50:,:,0].max()<c['dist']+.285-.055)
    true_power=bool(a['power2'][-1,1])
    if (stable,clear,true_power)!=(r['stable'],r['cleared'],r['power']):raise ValueError('end verification')
    success=bool(stable and clear and true_power and r['arrival'] and r['done'] and r['duration']-r['end_sec']>=1.-1e-8)
    if success!=r['success']:raise ValueError('outcome mismatch')
    position=None
    if r['operation_start'] is not None:
        k=round(r['operation_start']*50);y=q[k,3:7]
        yaw=math.atan2(2*(y[0]*y[3]+y[1]*y[2]),1-2*(y[2]**2+y[3]**2))
        position=math.hypot(q[k,0]-c['dist'],q[k,1]-c['side'])
        if abs(position-r['position_error'])>1e-9:raise ValueError('docking position')
        arrived=bool(position<.06 and abs(yaw)<.18 and tilt[k]<.15 and np.linalg.norm(v[k,:2])<.1)
        if arrived!=r['arrival']:raise ValueError('docking quality')
    out={k:r.get(k) for k in ('group','seed','mode','success','power','fall','stable','cleared','arrival','false_on','duration','approach_done','operation_start','door_contact','lever_contact','power_on','slip_mm')}
    out.update(position_cm=None if position is None else position*100,
               verified_substeps=len(fz)-1,source=str(f['source']),hash=str(f['hash']),
               nonfoot_contacts=len(json.loads(str(f['extra_ground']))),
               extra_contacts=len(json.loads(str(f['other']))),
               momentum_err_Ns=np.max(np.linalg.norm(residual,axis=1)),
               stat_bw=N[-50:].mean(),door_peak_N=f['palms'][:,0].max(),lever_peak_N=f['palms'][:,1].max(),
               loaded_end=(F[-50:].min(1)>.15).mean(),end_span_cm=100*abs(np.diff(a['feet'][-1,:,:,0].mean(1))[0]))
    ev=events(a,f)
    if s is None or s<1.8:return out,ev
    out.update(signature(ev,s,door))
    for m,d in ((.01,.06),(.05,.10)):
        probe=signature(events(a,f,m,d),s,door)
        for name in ('small_all','clean_end','readjust'):
            out[name+'_'+str(round(m*100))]=probe[name]
    run=(t>1.)&(t<s-.75)
    cruise=[e['gap_cm'] for e in ev if 1.<e['on_s']<s-.75]
    # Use legacy kinematic criterion for wrist comparison, recompute independently.
    speed=np.hypot(filt(v[:,0],9),filt(v[:,1],9))
    wrist=a['wrists'][:,1,2]-q[:,2];up=wrist>np.median(wrist[run])+.055
    rise=first(up&(t>s-1.6),10,t)
    rest=first((speed<.075)&(t>s-.58),15,t)
    # Require shared force support for .4 s plus low kinematic speed.
    loaded=(F.min(1)>.15)
    balanced=first(loaded&(t[1:]>s-.35)&(speed[1:]<.075),20,t[1:])
    arm=np.diff(a['wrists'][:,1]-q[:,:3],axis=0)/.02
    seg=(t>s-1.)&(t<s+1.2)
    post=(t>=s)&(t<s+1.2)
    sel=(t[1:]>s-1.)&(t[1:]<s+1.2)
    ft=a['feet'].mean(2)
    side=com[:,1]-ft[:,:,1].mean(1)
    ss=run[1:]&(F.min(1)<.02)&(F.max(1)>.5)
    signed=np.sign(F[:,0]-F[:,1])*side[1:]
    out.update(cruise_cm=float(np.median(cruise)) if cruise else None,
        cruise_speed=(q[run,0][-1]-q[run,0][0])/np.ptp(t[run]) if run.sum()>=2 else None,
        support_side=float(np.mean(signed[ss]>0)) if ss.any() else None,
        support_shift_cm=100*np.mean(signed[ss]) if ss.any() else None,
        wrist_s=rise,rest_s=rest,balanced_s=balanced,
        wrist_lead_s=None if rise is None or rest is None else rest-rise,
        wrist_overlap_s=None if rest is None else .02*np.sum(up&(speed>.09)&(t<rest)&(t>s-1.4)),
        balance_lag_s=None if balanced is None else balanced-s,
        sway_cm=100*np.ptp(com[seg,1]),post_cm=100*np.ptp(com[post,1]),
        py_rms=np.sqrt(np.mean(p[post,1]**2)),py_peak=np.max(np.abs(p[post,1])),
        Lroll_rms=np.sqrt(np.mean(L[post,0]**2)),
        share_tv=np.abs(np.diff(filt(left)[sel])).sum(),
        peak_bw=np.max(N[sel]),min_bw=np.min(N[sel]),
        share_rate=np.max(np.abs(np.diff(filt(left)[sel])))/.02,
        wrist_peak_mps=np.linalg.norm(arm[sel],axis=1).max())
    anchor=out['anchor_s']
    if anchor is not None and anchor+1.<=t[-1]:
        k=np.searchsorted(t,anchor)
        ii=slice(k,k+50)
        ip=slice(k-1,k+49)
        lat=com[ii,1]
        late=p[ii,1]
        aL=filt(left)[ip]
        # Avoid disguising slide under load as a clean terminal stance. This proxy
        # sums 20 ms tangential movements of continuously loaded sphere centres.
        sphere=f['ground'][1:,:,:,2].reshape(-1,10,2,4).mean(1)/w
        bearing=sphere[ip]>.02
        active=bearing[1:]&bearing[:-1]
        travel=np.linalg.norm(np.diff(a['feet'][ii,:,:,:2],axis=0),axis=-1)
        drift=1000.*np.sum((travel*active).sum(2)/np.maximum(1,active.sum(2)),axis=0)
        shares=t[1:][ip]
        until=first(loaded[ip]&(speed[ii]<.075),10,shares)
        out.update(resway_cm=100*np.ptp(lat),reverse_cm=100*(np.abs(np.diff(lat)).sum()-abs(lat[-1]-lat[0])),
                   residual_py_rms=np.sqrt(np.mean(late**2)),residual_py_peak=np.max(np.abs(late)),
                   excess_tv=np.abs(np.diff(aL)).sum()-abs(aL[-1]-aL[0]),
                   residual_bw=np.max(N[ip]),new_unload_ms=20*(F[ip].min(1)<.02).sum(),
                   residual_both=np.mean(loaded[ip]),residual_dpy=np.abs(np.diff(late)).sum(),
                   residual_drift_mm=drift.mean(),residual_drift_max_mm=drift.max(),
                   steady_lag_s=None if until is None else until-anchor,
                   backtrack_cm=100*(np.max(com[ii,0])-com[ii,0][-1]))
    return out,ev
