"""Reproducible FK of the cgspeed CMU BVH conversion, requiring only NumPy."""
from pathlib import Path
from hashlib import sha256
import io,json
import numpy as np

ROOT=Path(__file__).resolve().parent
FPS=120.
SCALE=.0254/.45
VERSION='09a07f54f3bbb58797325f009282d0b2048a2871'
SOURCE='https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/'+VERSION+'/'
JOINTS={
    'pelvis':'Hips','left_hip':'LeftUpLeg','left_knee':'LeftLeg','left_ankle':'LeftFoot','left_toe':'LeftToeBase',
    'right_hip':'RightUpLeg','right_knee':'RightLeg','right_ankle':'RightFoot','right_toe':'RightToeBase',
    'chest':'Spine1','head':'Head','left_shoulder':'LeftArm','left_elbow':'LeftForeArm','left_wrist':'LeftHand',
    'right_shoulder':'RightArm','right_elbow':'RightForeArm','right_wrist':'RightHand'}
def rot(deg,axis):
    angle=np.deg2rad(deg)
    c=np.cos(angle);s=np.sin(angle)
    M=np.zeros((len(angle),3,3))
    i='XYZ'.index(axis)
    j=(i+1)%3;k=(i+2)%3
    M[:,i,i]=1;M[:,j,j]=M[:,k,k]=c; M[:,k,j]=s;M[:,j,k]=-s
    return M
def parse(file):
    header,motion=file.read_text(encoding='ascii').split('MOTION')
    desc=motion.strip().splitlines()
    count=int(desc[0].split(':')[1]);dt=float(desc[1].split(':')[1])
    raw=np.loadtxt(io.StringIO('\n'.join(desc[2:])))
    assert len(raw)==count and abs(1./dt-FPS)<.002 and np.isfinite(raw).all()
    path=[];bones={};total=0
    for line in header.strip().splitlines():
        fields=line.split()
        if not fields:continue
        if fields[0] in ('ROOT','JOINT','End'):
            name=fields[1] if fields[0]!='End' else path[-1]+'_tip'
            assert name not in bones
            bones[name]=dict(parent=path[-1] if path else '',channels=[])
            path.append(name)
        elif fields[0]=='}':path.pop()
        elif fields[0]=='OFFSET':
            bones[path[-1]]['offset']=np.array(fields[1:],dtype=float)
        elif fields[0]=='CHANNELS':
            n=int(fields[1]);assert n==len(fields)-2
            bones[path[-1]]['channels']=list(enumerate(fields[2:],total))
            total+=n
    assert not path and raw.shape==(count,total)
    return bones,raw,dt
def fk(bones,raw):
    I=np.broadcast_to(np.eye(3),(len(raw),3,3))
    xyz={};R={};error=0.
    for name,bone in bones.items():
        parent=bone['parent']
        rot_abs=I if not parent else R[parent]
        pos=np.array(np.broadcast_to(bone['offset'],(len(raw),3)),copy=True)
        for col,channel in bone['channels']:
            if channel.endswith('position'):
                assert not parent
                pos[:,'XYZ'.index(channel[0])]+=raw[:,col]
            else:
                assert channel.endswith('rotation')
                rot_abs=rot_abs@rot(raw[:,col],channel[0])
        R[name]=rot_abs
        xyz[name]=xyz[parent]+np.einsum('bij,bj->bi',R[parent],pos) if parent else pos
        if parent:
            actual=np.linalg.norm(xyz[name]-xyz[parent],axis=1)
            error=max(error,np.max(np.abs(actual-np.linalg.norm(bone['offset']))))
    assert error<1e-9
    # Original BVH +Z is neutral front, +X left, +Y up. Cyclic permutation preserves handedness.
    perm=[2,0,1]
    world=np.stack([xyz[name][:,perm]*SCALE for name in JOINTS.values()],axis=1)
    matrices=np.stack([R[name][:,perm,:][:,:,perm] for name in JOINTS.values()],axis=1)
    return world,matrices,float(error*SCALE)
def smooth(x,sigma=4):
    n=3*sigma
    weights=np.exp(-.5*(np.arange(-n,n+1)/sigma)**2);weights/=weights.sum()
    return np.convolve(np.pad(x,n,mode='reflect'),weights,mode='valid')
def events(local):
    # Maximal forward separation of the feet is a phase landmark, not a measured contact.
    spread=smooth(local[:,3,0]-local[:,7,0],5)
    peaks=[] 
    for sign in [1,-1]:
        a=sign*spread
        cand=np.flatnonzero((a[1:-1]>a[:-2])&(a[1:-1]>=a[2:])&(a[1:-1]>.125))+1
        kept=[]
        for i in sorted(cand,key=lambda j:-a[j]):
            if all(abs(i-j)>int(.46*FPS) for j in kept):kept.append(i)
        peaks.extend([(int(i),sign) for i in kept])
    peaks=sorted(peaks)
    dt=[(j-i)/FPS for (i,s),(j,t) in zip(peaks,peaks[1:]) if s!=t and .26<(j-i)/FPS<1.15]
    cadence=60./np.median(dt) if len(dt)>=2 else None
    return np.array(peaks,dtype=np.int32).reshape(-1,2),cadence
def read_clip(file):
    bones,raw,dt=parse(file)
    w,R,err=fk(bones,raw)
    # Bruce Hahne prepended a rest-pose sample. It is not a recorded human frame.
    assert np.max(abs(raw[0,3:6]))<1e-5
    tpose=w[0].copy();w=w[1:];R=R[1:]
    assert tpose[13,1]>tpose[11,1] and tpose[16,1]<tpose[14,1]
    yaw=np.unwrap(np.arctan2(R[:,0,1,0],R[:,0,0,0]))
    trans=w-w[:,:1]
    yaw_R=rot(np.rad2deg(yaw),'Z')
    local=trans@yaw_R
    full=trans@R[:,0]
    np.testing.assert_allclose(local@yaw_R.transpose(0,2,1)+w[:,:1],w,atol=1e-10)
    np.testing.assert_allclose(full@R[:,0].transpose(0,2,1)+w[:,:1],w,atol=1e-10)
    assert np.min(local[:,1,1]-local[:,5,1])>.09
    peaks,cadence=events(local)
    frames=len(w)
    arr=dict(names=np.array(list(JOINTS)),world=w,local=local,local_full=full,world_R=R,root_R=R[:,0],yaw=yaw,
        root=w[:,0],time=np.arange(frames)/FPS,fps=FPS,source_frame=np.arange(1,frames+1),
        extrema=peaks,metres_per_unit=SCALE,tpose=tpose)
    velocity=np.stack([np.gradient(smooth(w[:,0,j],7),1/FPS) for j in (0,1)],axis=1)
    speed=np.linalg.norm(velocity,axis=1)
    subject,trial=map(int,file.stem.split('_'))
    report=dict(id=file.stem,source=SOURCE+'data/'+str(subject).zfill(3)+'/'+file.name,
        official=f'https://mocap.cs.cmu.edu/search.php?subjectnumber={subject}&trinum={trial}',
        raw_sha256=sha256(file.read_bytes()).hexdigest(),bytes=file.stat().st_size,header_dt=dt,
        count=frames,seconds=frames/FPS,last_sample_s=(frames-1)/FPS,rate_hz=FPS,
        median_step_cadence_spm=cadence,step_extrema=peaks.tolist(),
        yaw_change_deg=float(np.rad2deg(yaw[-1]-yaw[0])),pelvis_median_height_m=float(np.median(w[:,0,2])),
        pelvis_net_m=float(np.linalg.norm(w[-1,0,:2]-w[0,0,:2])),
        median_horizontal_speed_mps=float(np.median(speed)),end_speed_mps=float(np.median(speed[-48:])),
        toe_low_p05_m=float(np.percentile(w[:,[4,8],2],5)),max_bone_length_error_m=err)
    return arr,report
def convert():
    labels={}
    index=ROOT/'cmu-mocap-index-text.txt'
    for line in index.read_text(encoding='latin-1').splitlines():
        if '\t' in line:
            key,value=line.split('\t',1);labels[key.strip()]=value.strip()
    stats=[]
    for file in sorted(ROOT.glob('*.bvh')):
        arr,rec=read_clip(file)
        rec['description']=labels[file.stem]
        np.savez_compressed(file.with_suffix('.npz'),**arr)
        stats.append(rec)
        print(file.stem,rec['description'],rec['count'],[round(rec[k],3) if rec[k] is not None else None for k in ('seconds','median_step_cadence_spm','yaw_change_deg','pelvis_median_height_m','pelvis_net_m','median_horizontal_speed_mps','end_speed_mps','toe_low_p05_m')],flush=True)
    info=dict(upstream='https://mocap.cs.cmu.edu/',faq='https://mocap.cs.cmu.edu/faqs.php',mirror=SOURCE,
       credit='Carnegie Mellon University Graphics Lab Motion Capture Database. NSF EIA-0196217. BVH conversion by Bruce Hahne.',
       joint_map=JOINTS,fps=FPS,scale_m=SCALE,sources=stats)
    (ROOT/'records.json').write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':convert()
