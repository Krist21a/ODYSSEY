"""CMU kinematic references. No training, force labels or measured heel markers."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import json,csv

HERE=Path(__file__).resolve().parent
RAW=HERE.parents[1]/'p18/rawhuman'
TRAIN=('07_04','07_05')
SUPPORT=('16_27','16_29','82_08','16_33')
GRID=512
PHASE=np.arange(GRID)/GRID
TAU=2*np.pi
def norm(v):return np.linalg.norm(v,axis=-1)
def unit(v):return v/np.maximum(norm(v)[...,None],1.e-12)
def sm(x,hz,seconds=.04):
    sigma=hz*seconds
    radius=max(1,int(np.ceil(3*sigma)))
    filt=np.exp(-.5*(np.arange(-radius,radius+1)/sigma)**2)
    filt/=filt.sum()
    return np.apply_along_axis(lambda z:np.convolve(np.pad(z,radius,mode='edge'),filt,'valid'),0,x)
def rms(x):return float(np.sqrt(np.mean(x*x)))
def heading(x):return np.unwrap(np.arctan2(x[:,1],x[:,0]))
def unwrap_zero(a):return np.unwrap(np.angle(np.exp(1j*a)))
def signed_vel(x,hz):return np.gradient(sm(x,hz),1./hz,axis=0)
def transfer(hz,left,right):
    # A low horizontal speed relative to the other ankle suggests that side is planted.
    a,b=(norm(signed_vel(v[:,:2],hz)) for v in (left,right))
    return (b-a)/(a+b+.1)
def human_foot(z,a):
    """Align a virtual sole to the quiet portion of the trial, each foot independently."""
    w=z['world'];R=z['world_R'][:,a];hz=float(z['fps'])
    P=w[:,a];toe=w[:,a+1]
    speed=norm(signed_vel((P+toe)*.5,hz))
    quiet=speed<=np.percentile(speed,22)
    # The BVH contains ToeBase and ankle, but no heel. Fit sole-up in ankle coordinates.
    up=unit(np.median(R[quiet,2,:],axis=0))
    ray=np.median(np.einsum('tji,tj->ti',R,toe-P),axis=0)
    plane=ray-up*(ray@up)
    F=norm(plane)
    # Preserve the measured horizontal toe arm. Borrow only aspect ratios from G1's pads.
    B=F*.05/.12
    H=F*.035/.12
    ground=np.median(P[quiet,2])-H
    fwd=R@unit(plane);vertical=R@up
    fore=P+F*fwd-H*vertical
    heel=P-B*fwd-H*vertical
    info=dict(quiet_frames=int(quiet.sum()),quiet_speed_threshold_mps=float(np.percentile(speed,22)),
              floor_m=ground,front_arm_m=F,back_arm_m=B,down_arm_m=H,neutral_up_in_ankle=up.tolist())
    return P,fore,heel,ground,info
def common(w,hz,yaw,foot_L,foot_R):
    """World positions ordered as in P1.8 rawhuman. Horizontal forward is x, lateral left is y."""
    def axis(theta,x):
        co=np.cos(theta);si=np.sin(theta)
        return x[:,0]*co+x[:,1]*si,-x[:,0]*si+x[:,1]*co
    root=w[:,0]
    la,ra=w[:,3],w[:,7]
    L=np.mean([np.median(norm(w[:,i]-w[:,i+1])+norm(w[:,i+1]-w[:,i+2])) for i in (1,5)])
    # Smooth out pelvic yaw oscillations for a separate path-heading comparison.
    track=sm(np.unwrap(yaw),hz,.28)
    delta=root-(la+ra)*.5
    dy=axis(yaw,delta)[1]
    dx,dy_path=axis(track,delta)
    hips=.5*(w[:,1]+w[:,5])
    hip_axis=w[:,1]-w[:,5]
    shoulder_axis=w[:,11]-w[:,14]
    hip=heading(hip_axis)-np.pi/2
    shoulder=heading(shoulder_axis)-np.pi/2
    separation=axis(yaw,la-ra)[0]
    v=signed_vel(root[:,:2],hz)
    d=dict(root_mid_y_m=dy,root_mid_y_L=dy/L,root_mid_y_path_L=dy_path/L,
        hip_mid_y_L=axis(yaw,hips-(la+ra)*.5)[1]/L,
        root_mid_x_L=dx/L,root_height_m=root[:,2],body_speed_mps=norm(v),
        ankle_gap_x_L=separation/L,ankle_width_path_L=axis(track,la-ra)[1]/L,
        left_anchor_proxy=transfer(hz,la,ra),
        hip_yaw_rad=unwrap_zero(hip-track),shoulder_yaw_rad=unwrap_zero(shoulder-track),
        shoulder_hip_yaw_rad=unwrap_zero(shoulder-hip),
        hip_tilt_rad=np.arctan2(hip_axis[:,2],norm(hip_axis[:,:2])),
        shoulder_tilt_rad=np.arctan2(shoulder_axis[:,2],norm(shoulder_axis[:,:2])))
    for side,k,foot in [('L',1,foot_L),('R',5,foot_R)]:
        a,front,back,g,_=foot
        knee=w[:,k+1]
        thigh=knee-w[:,k]
        shin=a-knee
        knee_flex=np.arccos(np.clip((unit(thigh)*unit(shin)).sum(-1),-1,1))
        arm=w[:,k+11]-w[:,k+10]
        df=front-back
        pitch=np.arctan2(df[:,2],norm(df[:,:2]))
        values=dict(knee_rad=knee_flex,thigh_rad=np.arctan2(axis(yaw,thigh)[0],-thigh[:,2]),
            shoulder_swing_rad=np.arctan2(axis(yaw,arm)[0],-arm[:,2]),
            ankle_height_L=(a[:,2]-g)/L,fore_height_L=(front[:,2]-g)/L,
            heel_height_L=(back[:,2]-g)/L,foot_pitch_rad=pitch,
            fore_x_ankle_L=axis(yaw,front-a)[0]/L,heel_x_ankle_L=axis(yaw,back-a)[0]/L,
            fore_z_ankle_L=(front[:,2]-a[:,2])/L,heel_z_ankle_L=(back[:,2]-a[:,2])/L)
        for k,x in values.items():d[side+'_'+k]=x
    return d,float(L)
def clip(key):
    path=RAW/(key+'.npz')
    with np.load(path,allow_pickle=False) as data:z=dict(data)
    hz=float(z['fps']);w=z['world'];yaw=z['yaw']
    left=human_foot(z,3);right=human_foot(z,7)
    d,L=common(w,hz,yaw,left,right)
    for tag,i in [('L',3),('R',7)]:
        d[tag+'_toe_measured_z_ankle_L']=(w[:,i+1,2]-w[:,i,2])/L
    assert all(np.isfinite(x).all() for x in d.values())
    info=dict(name=key,sha256=sha256(path.read_bytes()).hexdigest(),leg_m=L,fps=hz,
              left_virtual_sole=left[-1],right_virtual_sole=right[-1],frames=len(w))
    return z,d,info
def intervals(events):
    # Align a full left-lead / right-lead / left-lead sequence, no extrapolation.
    return [[int(i),int(j),int(k)] for (i,a),(j,b),(k,c) in zip(events,events[1:],events[2:]) if a==1 and b==-1 and c==1]
def align(d,indices):
    a,b,c=indices
    # P1.8 convention. theta = 0.25 cycles when L ankle is farthest forward.
    t=np.interp(np.mod(PHASE-.25,1.),[0.,.5,1.],[a,b,c])
    order=np.arange(len(next(iter(d.values()))))
    return {k:np.interp(t,order,y) for k,y in d.items()}
def describe_cycle(z,d,L,indices):
    a,b,c=indices;hz=float(z['fps'])
    p=z['world'][:,0,:2]
    length=norm(p[c]-p[a])
    duration=(c-a)/hz
    return dict(landmarks=indices,stride_s=duration,step_interval_s=duration*.5,step_rate_spm=120/duration,
        advance_per_step_m=length*.5,advance_per_step_L=length*.5/L,net_speed_mps=length/duration,
        peak_to_peak_root_mid_y_m=float(np.ptp(d['root_mid_y_m'][a:c])),
        peak_to_peak_root_mid_y_L=float(np.ptp(d['root_mid_y_L'][a:c])))
ODD=['root_mid_y_m','root_mid_y_L','root_mid_y_path_L','hip_mid_y_L','ankle_gap_x_L',
     'left_anchor_proxy','hip_yaw_rad','shoulder_yaw_rad','shoulder_hip_yaw_rad','hip_tilt_rad','shoulder_tilt_rad']
def symmetrize(d):
    def reflect(k):
        other=('R_' if k[:2]=='L_' else 'L_')+k[2:] if k[:2] in ('L_','R_') else k
        return np.roll(d[other],GRID//2)*(-1 if k in ODD else 1)
    return {key:.5*(d[key]+reflect(key)) for key in d}
def design(phase,h=5):
    a=np.arange(1,h+1)[None,:]*(phase*TAU)[:,None]
    return np.column_stack((np.ones(len(a)),np.sin(a),np.cos(a)))
def cycle_fit(names):
    cycles=[];details=[]
    for k in names:
        z,d,info=clip(k)
        idx=intervals(z['extrema'])
        assert len(idx)==2
        info['cycles']=[describe_cycle(z,d,info['leg_m'],tri) for tri in idx]
        details.append(info)
        cycles.extend(align(d,tri) for tri in idx)
    keys=list(cycles[0])
    raw=np.stack([np.column_stack([r[k] for k in keys]) for r in cycles])
    sym=symmetrize({k:raw[:,:,i].mean(0) for i,k in enumerate(keys)})
    arr=np.column_stack([sym[k] for k in keys])
    D=design(PHASE)
    coeff=np.linalg.lstsq(D,arr,rcond=None)[0]
    fitted=D@coeff
    waves={k:fitted[:,i] for i,k in enumerate(keys)}
    waves['root_mid_dy_L_per_cycle']=np.gradient(np.pad(waves['root_mid_y_L'],1,mode='wrap'))[1:-1]*GRID
    single=[c for rec in details for c in rec['cycles']]
    medians={k:float(np.median([c[k] for c in single])) for k in single[0] if k!='landmarks'}
    profiles={}
    for i,k in enumerate(keys):
        y=fitted[:,i]
        profiles[k]=dict(min=float(y.min()),max=float(y.max()),mean=float(y.mean()),p2p=float(np.ptp(y)),
              max_phase=float(PHASE[y.argmax()]),min_phase=float(PHASE[y.argmin()]),sin1=float(coeff[1,i]),cos1=float(coeff[6,i]))
    doc=dict(fit_keys=list(names),cycles=len(cycles),cycle_medians=medians,features=profiles,clips=details)
    return waves,dict(phase=PHASE,names=np.array(keys),raw_cycles=raw,coeff=coeff,**waves),doc
if __name__=='__main__':
    ref,arr,report=cycle_fit(TRAIN)
    np.savez_compressed(HERE/'walk_fit.npz',**arr)
    (HERE/'walk_fit.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(report['cycle_medians'])
    for k in ('root_mid_y_L','left_anchor_proxy','L_knee_rad','L_foot_pitch_rad','shoulder_hip_yaw_rad','hip_yaw_rad','L_fore_height_L','L_heel_height_L','L_shoulder_swing_rad'):
        print(k,{n:round(x,4) for n,x in report['features'][k].items()})
