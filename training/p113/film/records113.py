"""Read only recorded 50 Hz trajectories. Reuse P1.9 measurement and camera geometry."""
from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace
import hashlib
import json
import math
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
TRAIN=HERE.parents[1]
BASE=HERE.parent/'run/eval'
sys.path.insert(0,str(TRAIN/'p19'))
import film_data
from film_data import public_human, source_index
from motion19 import support, summarize, CUES, plan, schedule, DT, landing_events
from p17e import cinema as base
from cinema_stage import lens
from surface113 import enrich,ground,SurfaceStudio

LABELS={'p111':'P1.11   /   实时决策','p112':'P1.12   /   动量协调',
        'p113':'P1.13   /   MPC + WBC','height':'P1.13   /   附加高度图'}
RESULTS={'pass':'精停达标','fall':'跌倒','pause':'中停未稳','position':'位置超限',
         'heading':'朝向超限','moving':'末段未稳','no_steps':'落脚不足',
         'short':'未通过','contact':'异常接触'}
VERSIONS=('p111','p112','p113')
HEIGHT=('p112','p113','height')
PREVIEW=('p110','p111','p112')

def human_record(case):
    if case.get('human')!='104_13':return film_data.human_record(case)
    # Local CMU record with independent timing and no measured external force.
    # Keep the historical loader, trial arrays, and all previous releases immutable.
    key='104_13'
    root=TRAIN/'p110'
    info=json.loads((root/'104_13.json').read_text(encoding='utf8'))
    previous=film_data.RAW
    names=film_data.HUMAN_NAMES
    original=names.get(key)
    try:
        film_data.RAW=root
        names[key]='踉跄行走'
        h=film_data.human_record(case)
    finally:
        film_data.RAW=previous
        if original is None:names.pop(key,None)
        else:names[key]=original
    if (h['sha256']!=info['converted_sha256'] or h['fps']!=120 or h['first']!=0 or
            h['last']!=549 or h['loop'] or case.get('slow')):
        raise ValueError('Use only the complete, original-speed 104_13 record')
    h.update(stumble=True,step_cm=None,cadence=None,
             note='CMU StumbleWalk. The external force applied to the G1 trials is not a human measurement.')
    return h


class Studio(SurfaceStudio):
    def human(self,h,index,cam):
        if not h.get('stumble'):return super().human(h,index,cam)
        # Keep a world-fixed view while the participant turns almost a full revolution.
        # Only the camera changes. Raw orientation, spatial coordinates and time do not.
        v=self.model.vis.global_
        fovy=v.fovy
        try:
            v.fovy=34.0
            return super().human(dict(h,yaw_change_deg=0.),index,cam)
        finally:v.fovy=fovy


@lru_cache(maxsize=1)
def episodes():
    data=json.loads((BASE/'episodes.json').read_text(encoding='utf-8-sig'))
    variants=BASE/'variants.json'
    if variants.exists():
        data.extend(r for r in json.loads(variants.read_text(encoding='utf-8-sig')) if r['family']=='height')
    answer={}
    for item in data:
        key=item['seed'],item['family']
        if key in answer:raise ValueError('Duplicate episode '+str(key))
        answer[key]=item
    return answer

def paired(t,version):
    """Record only post-hoc diagnostics for the exact trial, never tune a rollout."""
    s=t['s']
    item=episodes()[s['seed'],version]
    if (item['n']!=t['end'] or bool(item['alive'])==t['fall'] or
            bool(item['precise'])!=t['row']['pass'] or
            item['hash']!=t['motion_sha256']):
        raise ValueError(f'Diagnostics do not match {s["seed"]} {version}')
    if len(s.get('pulses',[]))!=1 or not any(item.get(k) is not None for k in ('step_t','recovery_s')):return {}
    start=int(s['pulses'][0][0])
    keys=('step_t','step_foot','step_ref_t','step_kind','step_delay_s','step_world_cm',
          'step_relative_cm','step_adjusted','step_pair_valid','step_recovered','step_resumed',
          'recovery_s','resumed','same_cue_resumed')
    d={k:item.get(k) for k in keys}
    d['start']=start
    if d['step_t'] is not None:
        k=d['step_t']
        side=('left','right').index(d['step_foot'])
        if (not np.any((t['landings']==[k,side]).all(axis=1))
            or abs((k-start)*DT-d['step_delay_s'])>1.e-5 or d['step_world_cm']<1.9999):
            raise ValueError('Invalid matched landing '+str(d))
        if t['twin'] is not None:
            ref=t['twin']
            if ref.ndim!=3 or ref.shape[1:]!=(2,3) or not np.isfinite(ref).all():
                raise ValueError('Missing world coordinates for the no-push replay')
            np.testing.assert_allclose(t['feet'][:start+1],ref[:start+1],atol=1.e-7)
            actual=t['feet'][k,side,:2]
            initial=ref[d['step_ref_t'],side,:2]
            force=t['push'][start+1:start+6].sum(0)
            projected=100*(actual-initial)@force/np.linalg.norm(force)
            np.testing.assert_allclose(projected,d['step_world_cm'],atol=1e-5)
            d['actual_xy_m']=actual.tolist()
            d['twin_xy_m']=initial.tolist()
    if d['recovery_s'] is not None:
        d['confirmed']=start+5+round(d['recovery_s']/DT)
        if d['confirmed']>t['end']:raise ValueError('Confirmation past terminal frame')
    return d

def track(root,seed,version):
    label=LABELS[version] if root==BASE else f'{version}  /  布局预览'
    row={'path':f'traces/{seed}_{version}.npz','label':label}
    t=base.read_track(root,row)
    t['family']=version
    path=root/row['path']
    n=t['end']+1
    with np.load(path,allow_pickle=False) as f:
        for key in ('qvel','ctrl','cue','com','load','heeltoe','timing','upper_reference'):
            t[key]=f[key]
        t['angmom']=f['angmom'] if 'angmom' in f else None
        t['surfaces']=set(f['surfaces'].tolist()) if 'surfaces' in f else set()
        t['twin']=f['twin_feet'] if 'twin_feet' in f else None
        t['mpc']=None
        t['grid']=None
        if root==BASE and version=='height':
            z=f['height_m']
            if z.shape!=(n-1,16,2,2) or not np.isfinite(z).all():raise ValueError(('Height grid',path))
            t['grid']=z
        if root==BASE and version in ('p113','height'):
            plan_xy=f['mpc_step']
            side=f['mpc_side']
            norm=f['wbc_norm']
            if plan_xy.shape!=(n,2) or side.shape!=(n,) or norm.shape!=(n,):raise ValueError(('MPC/WBC count',path))
            if not np.isin(side,[-1,0,1]).all() or not np.all(norm>=0):raise ValueError('Unknown swing leg or WBC norm')
            t['mpc']=np.column_stack((plan_xy,side,norm))
            if not np.isfinite(t['mpc']).all():raise ValueError('MPC/WBC telemetry must be finite')
        for key in ('wall','body_impact'):
            t[key]=bool(f[key])
        if 'policy' in f and str(f['policy'])!=version:
            raise ValueError(f'Expected policy {version} in {path}, got {f["policy"]}')
    s=t['s']
    if s['seed']!=seed:raise ValueError('Wrong scenario for trace '+str(path))
    if s.get('slope',0) and s['terrain']!='flat':raise ValueError('Unsupported combined slope and obstacles')
    enrich(t,required=root==BASE)
    if t['end']!=s['n'] and not t['fall']:raise ValueError('Truncated before terminal frame')
    cmd,force=plan(s)
    if (not np.allclose(t['cmd'],cmd[:n]) or not np.allclose(t['push'],force[:n])
        or not np.array_equal(t['cue'][:n],schedule(s)[:n])):
        raise ValueError(f'Commands, cues or external forces disagree with the experiment in {path}')
    for k,shape in (('load',(n,2)),('feet',(n,2,3)),('com',(n,3)),('qvel',(n,35)),
                    ('contact',(n,2)),('track',(n,12)),('upper_reference',(n,17))):
        if t[k].shape!=shape or not np.isfinite(t[k]).all():raise ValueError((k,path))
    r=SimpleNamespace(n=n-1,t=t['track'],ct=t['contact'],ft=t['feet'],cmd=t['cmd'],ref=t['reference'],
                      s=s,q=t['qpos'],u=t['qvel'],ctrl=t['ctrl'],com=t['com'],timing=t['timing'],
                      heeltoe=t['heeltoe'],fall=t['fall'],wall=t['wall'],bad=t['body_impact'],hit=t['surfaces'])
    stats=summarize(r)
    gait=support(r)
    row.update(result=RESULTS[stats['reason']],cadence=stats['cadence'],speed_mps=stats['mean_forward_mps'],
               step_cm=gait['advance_cm'],error_cm=stats['error_cm'])
    row['pass']=bool(stats['precise'])
    t['landings']=landing_events(r)
    t['miss']=100*np.linalg.norm(t['qpos'][:,:2]-t['reference'][:n,:2],axis=1)
    t['tilt']=np.rad2deg(t['track'][:,4])
    t['gesture_error']=np.rad2deg(np.mean((t['qpos'][:,19:]-t['upper_reference'])**2,axis=1)**.5)
    t['motion_sha256']=hashlib.sha256(r.q.tobytes()+r.u.tobytes()+r.ctrl.tobytes()).hexdigest()
    t['pair']=paired(t,version) if root==BASE else {}
    return t

def phases(s,cmd,cues):
    ans=[]
    for k,(v,w) in enumerate(cmd):
        cue=int(cues[k])
        if cue:phase=CUES[cue]
        elif abs(v)+abs(w)<.0001:phase='准备' if k<s['a'] else '停步'
        elif abs(w)>.01:phase='左转' if w>0 else '右转'
        else:phase='直行' if v>=0 else '后退'
        if not ans or ans[-1][-1]!=phase:ans.append([k,k+1,phase])
        else:ans[-1][1]=k+1
    return ans

def layout(case,ts,ticks,human):
    view=case.get('view','oblique')
    close=view=='feet'
    upper=view=='upper'
    cam=lens({'close':close,'view':'oblique' if upper else view},ts)
    width=372 if human else 500
    cam.update(human=human,upper=upper,close=close,width=width,
               xs=(32,420,808,1196) if human else (34,550,1066))
    if close:cam.update(distance=1.86,elevation=-13.,z=.305)
    if upper:cam.update(distance=2.20,elevation=-6.,z=.958)
    if 'yaw_offset' in case:cam['azimuth']+=float(case['yaw_offset'])
    # One lens, one tracking path for all G1s. Only recorded intervals influence the crop.
    a=math.radians(cam['azimuth'])
    axis=np.array([math.sin(a),-math.cos(a)])
    xy=[]
    for t in ts:
        sel=slice(min(t['end'],ticks[0]),min(t['end'],ticks[-1])+1)
        pts=t['feet'][sel,:,:2] if close else t['qpos'][sel,None,:2]
        xy.extend(((pts-t['reference'][sel,None,:2])@axis).ravel())
    lo,hi=min(xy),max(xy)
    cam['shift']=.5*(lo+hi)*axis
    margin=.19 if close else (.47 if upper else .4)
    min_distance=(.5*(hi-lo)+margin)*2*base.H/width/(2*math.tan(math.radians(29.5)/2.))
    cam['distance']=max(cam['distance'],min_distance)
    return cam

def shots(case,preview=False):
    seed=case['seed']
    root=TRAIN/'p112/run/eval' if preview else BASE
    versions=PREVIEW if preview else HEIGHT if case.get('height') else VERSIONS
    ts=[track(root,seed,v) for v in versions]
    longest=max(ts,key=lambda t:t['end'])
    s=longest['s']
    for t in ts:
        if not (s==t['s'] and np.array_equal(longest['qpos'][0],t['qpos'][0]) and
              np.array_equal(longest['qvel'][0],t['qvel'][0]) and
              np.allclose(longest['reference'],t['reference'])):
            raise ValueError(f'Initial state, scenario or route disagree for seed {seed}')
    end=longest['end']
    a=max(0,round(case.get('start_s',0.)/DT))
    b=min(end,round(case.get('end_s',end*DT)/DT))
    if b<=a:raise ValueError('Empty replay interval')
    ticks=list(range(a,b+1,1 if case.get('slow') else 2))
    if ticks[-1]!=b:ticks.append(b)
    h=human_record(case)
    if h:
        if h.get('stumble'):
            if not s.get('pulses') or not np.isclose(a*DT,h['at']):
                raise ValueError('Compare independent 104_13 from frame one only')
        elif s.get('pulses') or any(c>0 for _,_,c in s.get('cues',[])) or h['loop']:
            raise ValueError('CMU walking may not represent a push, a gesture or a looped episode')
        if b*DT>h['at']+h['span']+1e-6:
            raise ValueError('Real CMU capture does not cover the selected interval')
    cam=layout(case,ts,ticks,h)
    if h and h.get('stumble'):
        u=h['points'][:,9]-h['points'][:,0]
        cam['trunk']=np.rad2deg(np.arctan2(np.linalg.norm(u[:,:2],axis=1),u[:,2]))
        cam['plane_speed']=np.linalg.norm(np.gradient(h['points'][:,0,:2],axis=0),axis=1)*h['fps']
        if not np.isclose(cam['trunk'].max(),64.85098849153,atol=.001):
            raise ValueError('104_13 trunk orientation changed')
    cmd=longest['cmd']
    # Full three-axis angular momentum magnitude. Use one common scale and clock per shot.
    peak=max(float(t['magnitude'][min(t['end'],a):min(t['end'],b)+1].max()) for t in ts)
    cam['momentum_scale']=max(.5,math.ceil(2.*peak)/2.)
    cam['terrain']=s['terrain']
    cam['slope']=float(s.get('slope',0.))
    cam['height']=bool(case.get('height'))
    cam['telemetry']=any(t['mpc'] is not None for t in ts)
    if cam['height'] and (cam['terrain'] not in ('riser','shards') or case.get('counter') in ('momentum','support')):
        raise ValueError('The height-profile inset is reserved for step/fragment views')
    cam['cues']=[(int(a),int(b),CUES[c]) for a,b,c in s.get('cues',[]) if c]
    cam['anticipate']=bool(cam['cues'] and not preview)
    cue=schedule(s)
    cam['notices']=[(int(j),CUES[int(cue[j])]) for j in np.flatnonzero(cue[1:]!=cue[:-1])+1]
    cam.update(phases=phases(s,cmd,longest['cue']),push=longest['push'],seed=seed,
               pulses=list(base.segments(np.linalg.norm(longest['push'],axis=1)>.01)),
               cue=longest['cue'],counter=case.get('counter','position'))
    return ts,cam,ticks,cmd
