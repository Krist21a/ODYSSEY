"""Joint-level imitation, independent temporal smoothness and physical scoring."""
from sim18 import *
from measures import summarize
from learn18 import cycle,ridge,periodic

def rms(a):
    return float(np.sqrt(np.mean(a*a))) if a.size else None

@lru_cache(maxsize=1)
def stride_model():
    # Subject 08 reserved exclusively for diagnostics. No trained policy dependencies.
    ph,q=cycle('08_04')
    return ridge(periodic(ph),q,.15)

def phase_match(r):
    # Estimate actual step phase from maximum fore-aft foot separation. Do not use the policy oscillator.
    if r.fall or (r.cues!=0).any():return None,None,None
    delta=r.ft[:,0,:2]-r.ft[:,1,:2]
    t=r.t[:,3]
    sep=delta[:,0]*np.cos(t)+delta[:,1]*np.sin(t)
    sep=np.convolve(np.pad(sep,2,mode='edge'),np.ones(5)/5.,'valid')
    active=r.cmd[:,0]>.105
    points=[]
    for i in range(4,len(sep)-4):
        if not active[i] or abs(sep[i])<.037:continue
        window=sep[i-4:i+5]
        if sep[i]*np.sign(sep[i])!=(window*np.sign(sep[i])).max():continue
        if points and sep[points[-1]]*sep[i]>0:
            if abs(sep[points[-1]])<=abs(sep[i]):points[-1]=i
        else:points.append(i)
    p=[];vals=[]
    for i,j in zip(points,points[1:]):
        if not (8<=j-i<=35 and active[i:j].all()):continue
        p.extend(np.linspace(.5*np.pi,1.5*np.pi,j-i,endpoint=False)+(np.pi if sep[i]<0 else 0))
        vals.extend(r.q[i:j,7:])
    if len(p)<35:return None,None,None
    observed=np.array(vals)
    ref=periodic(np.array(p))@stride_model()
    def score(idx):
        Y=observed[:,idx];X=ref[:,idx]
        X=X-X.mean(0);Y=Y-Y.mean(0)
        return float(np.mean((X*Y).sum(0)/np.maximum(1.e-9,np.linalg.norm(X,axis=0)*np.linalg.norm(Y,axis=0))))
    return score([15,18,22,25]),score([0,3,6,9]),score([12,13,14])

def human_score(r,phase_test=False):
    mask=r.cues>0
    pose=body=wrist=maxerr=None
    if mask.any():
        diff=(r.q[mask,19:]-STAND[12:]-r.human[mask])
        pose=math.degrees(rms(diff));body=math.degrees(rms(diff[:,:3]))
        maxerr=math.degrees(float(np.percentile(np.abs(diff),95.)))
        # FK wrist centers in the same pelvis frame. Compare actual qpos with the independent target.
        m=environment('flat').model;d=mj.MjData(m)
        ids=[m.body(side+'_wrist_yaw_link').id for side in ('left','right')]
        arr=[]
        for i in np.flatnonzero(mask):
            d.qpos[:]=r.q[i];mj.mj_kinematics(m,d)
            u=d.xpos[ids]
            d.qpos[19:]=STAND[12:]+r.human[i]
            mj.mj_kinematics(m,d)
            arr.append(np.linalg.norm(d.xpos[ids]-u,axis=-1))
        wrist=float(100.*np.mean(arr))
    accel=np.diff(r.u[:,6:],axis=0)/DT
    jerk=np.diff(accel,axis=0)/DT
    # Sample 2 is the first centered difference of velocities at samples 0,1,2.
    # Cover the first 0.70 s after every switch, including breaks and returns.
    changes=np.flatnonzero(np.diff(r.cues)!=0)+1
    command=np.flatnonzero(np.any(np.diff(r.cmd[:r.n+1],axis=0)!=0,axis=1))+1
    def window(events):
        t=np.arange(2,r.n+1);select=np.zeros(len(t),bool)
        for x in events:select|=(t>=x+1)&(t<=x+35)
        return select
    w=window(changes);c=window(command)
    jump=rms(np.diff(r.ctrl[1:],axis=0)[w,15:]/DT)
    arm,leg,trunk=phase_match(r) if phase_test else (None,None,None)
    return dict(summarize(r),pose_deg=pose,waist_deg=body,wrist_cm=wrist,angular_p95_deg=maxerr,
        cue_frames=int(mask.sum()),switches=len(changes),arm_jerk=rms(jerk[w,15:]),
        waist_jerk=rms(jerk[w,12:15]),switch_jerk=rms(jerk[w]),arm_accel=rms(accel[1:][w,15:]),
        cmd_jerk=rms(jerk[c]),cmd_arm_jerk=rms(jerk[c,15:]),arm_rate=rms(r.u[2:,21:][w]),
        control_rate=jump,human_arm_corr=arm,human_leg_corr=leg,human_trunk_corr=trunk,
        stop_jitter=rms(jerk[-20:]) if not r.fall else None)
