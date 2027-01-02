"""Protocol for P1.7E. Applied identically to all controllers; no call to a policy."""
from local import *
from scores import EXITS
from field import layout
def landing_events(r):
    # A valid event requires >=60 ms of flight and 40 ms of contact for that foot.
    c=r.ct
    if len(c)<6:return np.empty((0,2),int)
    events=np.argwhere((~c[:-4])&(~c[1:-3])&(~c[2:-2])&c[3:-1]&c[4:])
    events[:,0]+=3
    return events
def summarize(r):
    s=r.s;t=r.t
    a=s['a'];b=s['b'];n=r.n
    ref=r.ref;cmd=r.cmd
    target=ref[-1]
    errors=np.linalg.norm(t[:,:2]-ref[:n+1,:2],axis=1)
    miss=np.linalg.norm(t[-1,:2]-target[:2])
    dtheta=abs(t[-1,3]-target[2])
    direction=target[2];co=math.cos(direction);si=math.sin(direction)
    xx=t[-1,0]-target[0];yy=t[-1,1]-target[1]
    alive=not r.fall
    # A stationary end means both feet always in contact and low tilt/rates for 0.2 s.
    quiet=r.ct.all(axis=1)&(t[:,4]<=np.deg2rad(5))&(t[:,8]<=.5)
    stopped=bool(alive and quiet[-11:].all() and t[-11:,10].mean()<=.08)
    pause_error=[];pause_ok=True
    for aa,bb,v,w in s.get('segments',[]):
        if v==0 and w==0 and bb-aa>=43:
            good=bool(n>=bb and quiet[bb-10:bb+1].all() and t[bb-10:bb+1,10].mean()<=.08)
            pause_ok=pause_ok and good
            pause_error.append(float(errors[min(bb,n)]))
    # Completed commands must include both-foot stepping. No scoring for simply standing still.
    moving=(np.abs(cmd[:n+1]).sum(1)>.001)
    ev=landing_events(r)
    ev=ev[moving[ev[:,0]]]
    nev=len(ev)
    steps=bool(nev>=4 and len(np.unique(ev[:,1]))==2)
    cadence=None
    if nev>=3:
        intervals=np.diff(ev[:,0])*DT
        # Skip intervals that span intermediate standstill.
        intervals=intervals[[np.all(moving[i:j]) for i,j in zip(ev[:-1,0],ev[1:,0])]]
        if len(intervals)>=2:cadence=float(60./intervals.mean())
    j=np.arange(n+1)
    on=moving & (j>=a+22)
    cent=t[on];z=r.q[on,7:]
    if len(cent)>5:
        # Body posture metrics throughout commanded motion, excluding initial half-second.
        contact=r.ct[on]
        knee=z[:,[3,9]][contact]
        knee=float(np.mean(knee)*180/math.pi) if len(knee) else None
        elbow=np.rad2deg(np.ptp(z[:,[18,25]],axis=0)).mean()
        arm=np.rad2deg(np.ptp(z[:,[15,22]],axis=0)).mean()
        bob=np.ptp(cent[:,2])*100
        omega=np.sqrt((cent[:,8]**2).mean())
        legs=np.sqrt(np.mean(np.diff(r.u[:,6:18],axis=0)[on[1:]]**2))/DT
        acc=float(np.sqrt(np.mean(np.diff(r.u[:,6:],axis=0)[on[1:]]**2))/DT)
        cvel=np.diff(r.ctrl,axis=0)[on[1:]]
        target_rate=np.sqrt((cvel**2).mean())/DT
        mean_v=np.mean(np.cos(cent[:,3])*cent[:,5]+np.sin(cent[:,3])*cent[:,6])
        # Horizontal travel per estimated step is reported only for forward command groups.
        length=100*mean_v*60/cadence if cadence else None
        flight=np.mean(contact.sum(axis=1)==0)
        path=float(np.mean(errors[on]))
    else:
        knee=elbow=arm=bob=omega=legs=acc=target_rate=mean_v=length=flight=path=None
    obstacle=s['terrain']!='flat'
    blocked=bool(r.wall or r.bad or (obstacle and any(i in r.hit and el[0]=='bottom' for i,el in enumerate(layout(s['terrain'])))))
    rear=float(r.ft[-1,:,0].min()-.09)
    crossed=not obstacle or rear>=EXITS[s['terrain']]
    safe=bool(stopped and steps and not blocked and crossed and pause_ok)
    done=bool(safe and miss<=.20 and dtheta<=.35)
    precise=bool(safe and miss<=.05 and dtheta<=.15)
    fine=bool(safe and miss<=.02 and dtheta<=.15)
    reason=('fall' if r.fall else 'contact' if blocked else 'short' if not crossed else 'no_steps' if not steps else
            'moving' if not stopped else 'pause' if not pause_ok else 'heading' if dtheta>.15 else 'position' if miss>.05 else 'pass')
    settle=None
    if stopped:
        # Time from stop command to the start of the last uninterrupted stationary interval.
        ok=quiet & (t[:,10]<.10)
        bad=np.where(~ok[b:])[0]
        settle=(int(bad[-1]+1) if len(bad) else 0)*DT
    return dict(seed=s['seed'],terrain=s['terrain'],n=n,duration=n*DT,alive=int(alive),stopped=int(stopped),
                done=int(done),precise=int(precise),fine=int(fine),reason=reason,crossed=int(crossed),unsafe=int(blocked),
                pause_ok=int(pause_ok),pause_error_cm=max(pause_error)*100 if pause_error else None,
                error_cm=100.*miss,along_cm=100.*(xx*co+yy*si),across_cm=100.*(yy*co-xx*si),yaw_deg=math.degrees(dtheta),
                path_mean_cm=100.*path if path is not None else None,settle_s=settle,
                x=t[-1,0],y=t[-1,1],ref_x=target[0],ref_y=target[1],angle_deg=np.rad2deg(t[-1,3]-t[0,3]),
                peak_deg=math.degrees(t[:,4].max()),slip_mm=1000*t[:,9].sum(),
                landings=nev,cadence=cadence,mean_forward_mps=mean_v,step_cm=length,support_knee_deg=knee,
                arm_span_deg=arm,elbow_span_deg=elbow,pelvis_range_cm=bob,rotation_rms=omega,leg_accel_rms=legs,
                joint_accel_rms=acc,target_rate_rms=target_rate,no_contact_fraction=flight)
