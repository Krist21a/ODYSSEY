"""Standing-free, stride-normalized kinematic comparison using the same marker definitions."""
import numpy as np
from p203.lab.whole import reference


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def coordination(t,sep,wrists,yaw,length):
    # Left-foot-forward and right-hand-forward both have positive longitudinal separation.
    dur=np.ptp(t)
    if dur<1.5:return {}
    u=t-t.mean()
    def detrend(x):return x-x.mean()-u*(u@x)/(u@u)
    ankle=detrend(sep); arm=detrend(wrists); y=detrend(np.unwrap(yaw))
    # Estimate common frequency from ankle separation (one gait cycle per two steps).
    hz=np.arange(.5,1.451,.005)
    ph=np.exp(-2j*np.pi*np.outer(hz,u))
    b=ph@ankle;k=int(np.argmax(np.abs(b)))
    a=ph[k]@arm; pel=ph[k]@y
    if abs(b[k])<.02*len(ankle):return {}
    return dict(arm_phase_deg=np.degrees(np.angle(a/b[k])),
                pelvis_phase_deg=np.degrees(np.angle(pel/b[k])),
                arm_abs_deg=abs(np.degrees(np.angle(a/b[k]))),
                phase_spm=120*hz[k],pelvis_yaw_deg=np.degrees(rms(y)),
                arm_span_ratio=rms(arm)/length, cross_r=float(np.corrcoef(arm,ankle)[0,1]) if np.ptp(arm)>1e-9 else None)


def mocap(path):
    r=reference(path)
    with np.load(path) as a:
        q=a['world'];t=a['time'];yaw=a['yaw']
        u=q[75,0,:2]-q[0,0,:2];u=u/np.linalg.norm(u)
        r.update(coordination(t,(q[:,3,:2]-q[:,7,:2])@u,(q[:,16,:2]-q[:,13,:2])@u,yaw,r['leg_m']))
    return r


def movement(a,r,h):
    t=a['time'];s=r['approach_done']
    if s is None or s<=1.8:return
    cruise=(t>1.)&(t<s-.75)
    q=a['qpos'];u=q[:,3:7].T
    yaw=np.arctan2(2*(u[0]*u[3]+u[1]*u[2]),1-2*(u[2]**2+u[3]**2))
    x=q[cruise,0]
    if len(x)<3 or np.ptp(x)<.1:return
    wr=a['wrists']
    r.update(coordination(t[cruise],h['ankle_sep_m'][cruise],(wr[:,1,0]-wr[:,0,0])[cruise],yaw[cruise],r['leg_m']))
    r.update(ankle_advance_cm=float(np.ptp(x)/np.ptp(t[cruise])*6000/r['cadence_mean_spm']) if r.get('cadence_mean_spm') else None)
    v=a['qvel'][cruise,6:35]
    r['energy_abs_J_m']=.02*np.abs(a['actuator_force'][cruise]*v).sum()/np.ptp(x)
    r['joint_jerk_rms']=rms(np.diff(v,n=2,axis=0)/.02**2)
