"""Package a single-file WebGL replay. Retain every recorded state, including failures."""
import argparse
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from records113 import HERE, BASE, TRAIN, shots, public_human
from film_data import HUMAN_BONES
from viewer17 import blob, track_data
from g1_env import G1Env, ASSET
from p18.interactive import visual_model
from cinema_signals import BONES, pivots
from cinema113 import preview_cases


def impacts(path,t,m):
    # Ground inserts terrain boxes before the exact same robot geoms (the reference has one floor).
    if not t['solids']:return []
    count=len(t['solids'])
    ids=[m.body(n+'_ankle_roll_link').id for n in ('left','right')]
    feet=np.flatnonzero(np.isin(m.geom_bodyid,ids)&(m.geom_type==mj.mjtGeom.mjGEOM_SPHERE))
    assert len(feet)==8 and m.geom_bodyid[0]==0 and m.geom_bodyid[1]!=0
    with np.load(path,allow_pickle=False) as f:
        pairs=f['contact_geom']
        where=f['contact_pos']
        offsets=f['contact_offsets']
    marks=[]
    for j,(a,b) in enumerate(pairs):
        if a>=count and b>=count:continue
        if a>=count:a,b=b,a
        geom=b-count+1
        if geom in feet:continue
        step=int(np.searchsorted(offsets,j,side='right')-1)
        body=m.body(int(m.geom_bodyid[geom])).name
        marks.append([step,body,t['solids'][a][0],where[j].tolist()])
    if bool(marks)!=t['body_impact']:raise ValueError('Non-sole contact does not match the recorded outcome')
    return marks


def build_case(case,preview,m,d):
    root=TRAIN/'p112/run/eval' if preview else BASE
    ts,cam,ticks,cmd=shots(case,preview)
    tracks=[]
    for j,t in enumerate(ts):
        row=t['row']
        path=root/row['path']
        tr=track_data(path,row,m,d)
        if tr['sha256']!=t['digest']:raise ValueError('A trace changed during export')
        tr.update(fall=t['fall'],ok=bool(row['pass']),speed_mps=row['speed_mps'],step_cm=row['step_cm'],
                  cadence=row['cadence'],landings=t['landings'].tolist(),pair=t['pair'],
                  mechanics=blob(np.column_stack((t['com'],t['load'])),'<f4'),
                  grid=None if t['grid'] is None else blob(t['grid'],'<f4'),
                  impact=impacts(path,t,m),family=t['family'],planning=None if t['mpc'] is None else blob(t['mpc'],'<f4'),
                  transfer=blob(t['lateral'],'<f4'),sole_xy=blob(t['sole_xy'],'<f4'),
                  angular=blob(t['angmom'],'<f4'),peak=int(np.argmax(t['magnitude'])),
                  arm_rms=blob(t['gesture_error'],'<f4'),clearance=blob(t['clearance'],'<f4'))
        if j==2:
            with np.load(path,allow_pickle=False) as data:
                tr['target']=blob(pivots(m,d,t['qpos'],data['mimic_target']),'<f4')
        tracks.append(tr)
    h=cam['human']
    human=public_human(h)
    if h:human['raw']=blob(h['points'],'<f4')
    if h and h.get('stumble'):
        human['angles']=cam['trunk'].round(4).tolist()
        human['speeds']=cam['plane_speed'].round(4).tolist()
    s=ts[0]['s']
    first=[int(a) for a,b in cam['pulses']]
    moving=np.linalg.norm(cmd,axis=1)>1e-5
    stops=(np.flatnonzero(moving[:-1]&~moving[1:])+1).tolist()
    return dict(title=('布局预览　' if preview else '')+case['title'],note=case['note'],tracks=tracks,human=human,seed=s['seed'],
                height=cam['height'],slope=cam['slope'],terrain=cam['terrain'],anticipate=cam['anticipate'],cues=cam['cues'],notices=cam['notices'],
                scale=max(.5,np.ceil(2*max(t['magnitude'].max() for t in ts))*.5),
                radius=max(1.,np.ceil(max(np.abs(t['lateral']).max() for t in ts))),course=ts[0]['solids'],goal=ts[0]['reference'][:,:2].round(7).tolist(),mu=s['mu'],gravity=s['g'],
                slow=bool(case.get('slow',False)),view=cam['view'],close=cam['close'],upper=cam['upper'],
                stops=stops,first=s['a'],last=s['b'],phases=cam['phases'],forces=first)


def build(preview=False):
    out=HERE/'preview' if preview else HERE
    out.mkdir(exist_ok=True)
    src=preview_cases() if preview else json.loads((HERE/'shots.json').read_text(encoding='utf-8-sig'))['cases']
    # The page presents complete trials, not the film's cropped intervals.
    # Combine per-shot annotations when the same trial has several camera cuts.
    for item in src:
        if any(z['seed']==item['seed'] and bool(z.get('height'))!=bool(item.get('height')) for z in src):
            raise ValueError('A route must keep the same three columns in every shot')
    model=G1Env().model
    data=mj.MjData(model)
    seen=set()
    cases=[]
    for item in src:
        if item['seed'] in seen:continue
        seen.add(item['seed'])
        source=next((z for z in src if z['seed']==item['seed'] and z.get('human')),item)
        cases.append(build_case(source,preview,model,data))
    if not cases:raise ValueError('No replay selected')
    cuts=[dict(seed=x['seed'],title=('布局预览　' if preview else '')+x['title'],note=x['note'],
               view=x['view'],close=x['view']=='feet',upper=x['view']=='upper',
               slow=bool(x.get('slow')),at=round(x.get('start_s',0.)*50),cmu=x.get('human')) for x in src]
    payload=json.dumps(dict(cases=cases,cuts=cuts,model=visual_model(model),bones=BONES,human_bones=HUMAN_BONES,
                            license=(ASSET/'LICENSE').read_text(encoding='utf8')),
                       ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    template=(HERE/'web113.html').read_text(encoding='utf8')
    if template.count('/*DATA*/null')!=1:raise ValueError('Missing HTML data slot')
    dest=out/'replay.html'
    dest.write_text(template.replace('/*DATA*/null',payload),encoding='utf8')
    print(len(cases),'complete 3-way cases,',dest.stat().st_size,'bytes')
    return dest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preview',action='store_true')
    args=p.parse_args()
    build(args.preview)
