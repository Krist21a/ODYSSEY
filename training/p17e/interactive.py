"""Generate a standalone P1.7E two-column WebGL replay from the recorded states."""
import argparse
import json
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'p17'),str(HERE.parent/'p16'),str(HERE.parent)]
from g1_env import G1Env,ASSET
from field import layout
from viewer17 import visual_model,track_data

def add_case(root,case,m,d):
    if len(case['tracks'])!=2:
        raise ValueError('Each case needs exactly two tracks')
    tracks=[]
    refs=[]
    starts=[]
    commands=[]
    pushes=[]
    for row in case['tracks']:
        path=root/row['path']
        track=track_data(path,row,m,d)
        t=track['time']
        if t!=[j*20000 for j in range(len(t))]:
            raise ValueError('Expected 50 Hz data in '+str(path))
        with np.load(path,allow_pickle=False) as src:
            spec=json.loads(str(src['scenario']))
            if spec['seed']!=case['seed']:raise ValueError('Scenario seed mismatch')
            ref=src['reference']
            if ref.shape!=(spec['n']+1,3) or not np.isfinite(ref).all():raise ValueError('No valid reference')
            refs.append(ref)
            starts.append(src['qpos'][0])
            commands.append(src['cmd'])
            pushes.append(src['push'])
            track.update(fall=bool(src['terminated']),ok=bool(row['pass']))
        cadence=row.get('cadence')
        track['cadence']=None if cadence is None or not math.isfinite(cadence) else round(float(cadence),1)
        err=row.get('error_cm')
        track['error_cm']=None if err is None or not math.isfinite(err) else round(float(err),1)
        tracks.append(track)
    common=min(map(len,commands))
    if not (np.array_equal(starts[0],starts[1]) and np.allclose(refs[0],refs[1]) and
            np.array_equal(commands[0][:common],commands[1][:common]) and
            np.array_equal(pushes[0][:common],pushes[1][:common])):
        raise ValueError('A pair must have the same start, planned route and force schedule')
    cmd=max(commands,key=len)
    moving=np.linalg.norm(cmd,axis=1)>1e-5
    stops=(np.flatnonzero(moving[:-1]&~moving[1:])+1).tolist()
    return dict(title=str(case['title']),note=str(case.get('note','')),tracks=tracks,
                course=layout(spec['terrain']),goal=refs[0][:,:2].round(7).tolist(),
                mu=float(spec['mu']),gravity=float(spec['g']),seed=int(case['seed']),
                slow=bool(case.get('slow',False)),view=case.get('view','oblique'),
                close=case.get('close',bool(case.get('slow',False))),stops=stops,
                first=spec['a'],last=spec['b'])

def build(source,output=None):
    source=Path(source).resolve()
    config=json.loads(source.read_text(encoding='utf-8-sig'))
    m=G1Env().model
    d=mj.MjData(m)
    model=visual_model(m)
    cases=[add_case(source.parent,c,m,d) for c in config['cases']]
    if not cases:raise ValueError('No comparison cases')
    payload=json.dumps(dict(cases=cases,model=model,license=(ASSET/'LICENSE').read_text(encoding='utf8')),
                       ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    template=(HERE/'interactive.html').read_text(encoding='utf8')
    if template.count('/*DATA*/null')!=1:raise ValueError('Missing HTML data slot')
    dest=Path(output).resolve() if output else source.with_name('replay.html')
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(template.replace('/*DATA*/null',payload),encoding='utf8')
    print(f"{len(cases)} comparisons, {len(model['parts'])} shells, "
          f"{sum(g[2] for g in model['parts'])//3} triangles, {dest.stat().st_size} bytes -> {dest}")
    return dest

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('gallery',type=Path,nargs='?',default=HERE/'run/eval/gallery.json')
    cli.add_argument('--output',type=Path)
    a=cli.parse_args()
    build(a.gallery,a.output)
