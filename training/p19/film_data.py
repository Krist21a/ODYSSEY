"""Shared timing and provenance for simultaneous, non-retimed CMU and G1 displays."""
from pathlib import Path
from functools import lru_cache
import hashlib, json, math, sys
import numpy as np

HERE=Path(__file__).resolve().parent
TRAIN=HERE.parent
RAW=TRAIN/'p18/rawhuman'
BASE=HERE/'run/eval'
sys.path[:0]=[str(p) for p in (HERE,TRAIN/'p18',TRAIN/'p17e',TRAIN/'p17',TRAIN/'p16',TRAIN)]

# 17 CMU joint centres. No extra time samples or synthesized foot contacts.
HUMAN_BONES=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
             (0,9),(9,10),(9,11),(11,12),(12,13),(9,14),(14,15),(15,16),(11,14)]
HUMAN_NAMES={'07_04':'慢走','07_05':'慢走','08_04':'慢走','16_27':'左转','16_29':'右转',
             '16_33':'停步','82_08':'起步','131_01':'行走与停车','113_21':'静立'}

@lru_cache(maxsize=12)
def raw_data(key):
    if key not in HUMAN_NAMES:raise ValueError(f'Unknown local CMU clip {key}')
    src=RAW/(key+'.npz')
    with np.load(src,allow_pickle=False) as z:
        p=z['world'];yaw=z['yaw'];fps=float(z['fps']);events=z['extrema']
        if not (fps==120 and p.shape==(len(yaw),17,3) and
                np.array_equal(z['source_frame'],np.arange(1,len(p)+1)) and
                np.allclose(z['time'],np.arange(len(p))/fps) and np.isfinite(p).all()):
            raise ValueError('Invalid human motion record: '+key)
    return p,yaw,events,fps,hashlib.sha256(src.read_bytes()).hexdigest()

def human_record(case):
    key=case.get('human')
    if not key:return None
    p,yaw,events,fps,sha=raw_data(key)
    first=round(float(case.get('human_start_s',0.))*fps)
    last=round(float(case.get('human_end_s',(len(p)-1)/fps))*fps)
    if not 0<=first<last<len(p):raise ValueError('Invalid frame interval for '+key)
    at=float(case.get('human_at_s',case.get('start_s',0.)))
    loop=bool(case.get('human_loop',False))
    # Heading and translation are fixed once for the entire clip, including turns.
    theta=float(yaw[first])
    c,s=math.cos(theta),math.sin(theta)
    shown=p[first:last+1].copy()
    shown[:,:,:2]=(shown[:,:,:2]-p[first,0,:2])@np.array([[c,-s],[s,c]])
    # Place the toe markers above the floor without changing any relative motion.
    z_offset=.026-float(shown[:,[4,8],2].min())
    shown[:,:,2]+=z_offset
    mid=.5*(yaw[first:last]+yaw[first+1:last+1])
    v=np.diff(p[first:last+1,0,:2],axis=0)*fps
    forward=np.sum(v*np.column_stack((np.cos(mid),np.sin(mid))),axis=1)
    events=events[(events[:,0]>=first)&(events[:,0]<=last)]
    # Consecutive contralateral ankle-separation maxima are kinematic proxies.
    # CMU BVH does not supply force plates or definitive touchdown times.
    spans=[];steps=[]
    for (i,side),(j,other) in zip(events[:-1],events[1:]):
        dt=(j-i)/fps
        if side==other or not .26<dt<1.15:continue
        delta=p[j,3 if other>0 else 7,:2]-p[i,3 if side>0 else 7,:2]
        a=.5*(yaw[i]+yaw[j])
        spans.append(float(dt))
        steps.append(float(delta@[math.cos(a),math.sin(a)])*100.)
    cadence=60./float(np.median(spans)) if len(spans)>=2 else None
    step_cm=float(np.median(steps)) if len(steps)>=2 else None
    return dict(id=key,name=HUMAN_NAMES[key],first=first,last=last,at=at,loop=loop,
                fps=fps,span=(last-first)/fps,points=shown,sha256=sha,
                speed_mps=float(forward.mean()),cadence=cadence,step_cm=step_cm,
                yaw_change_deg=float(np.degrees(yaw[last]-yaw[first])),
                horizontal_alignment_rad=-theta,vertical_offset_m=z_offset)

def source_index(h,seconds):
    """Index relative to the selected CMU interval. Cycles reset explicitly."""
    elapsed=seconds-h['at']
    if elapsed<0:return 0,0,'待播'
    end=h['span']
    if elapsed>end and not h['loop']:return h['last']-h['first'],1,'末帧停留'
    cycle=math.floor(elapsed/end) if h['loop'] else 0
    index=min(h['last']-h['first'],int(math.floor((elapsed-cycle*end)*h['fps']+.5)))
    return index,cycle+1,(f'循环 {cycle+1}' if h['loop'] else '播放中')

def public_human(h):
    return {k:v for k,v in h.items() if k!='points'} if h else None

def telemetry(path,row):
    with np.load(path,allow_pickle=False) as f:
        com,load=f['com'],f['load']
        n=len(f['time'])
        if com.shape!=(n,3) or load.shape!=(n,2) or not (np.isfinite(com).all() and np.isfinite(load).all()):
            raise ValueError('Invalid CoM or foot-load data in '+str(path))
        speed=row.get('speed_mps')
        if speed is None:
            t=f['track'];mask=np.linalg.norm(f['cmd'],axis=1)>.0001
            forward=t[:,5]*np.cos(t[:,3])+t[:,6]*np.sin(t[:,3])
            speed=float(np.mean(forward[mask])) if mask.any() else None
    return dict(com=com,load=load,speed_mps=speed,cadence=row.get('cadence'),step_cm=row.get('step_cm'))
