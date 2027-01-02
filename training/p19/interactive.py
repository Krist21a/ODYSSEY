"""Build a self-contained WebGL comparison of measured G1 trials and optional CMU motion."""
import argparse,json
from pathlib import Path
import mujoco as mj
import numpy as np
from film_data import HERE,human_record,public_human,HUMAN_BONES,telemetry
from p18.interactive import add_case as prior,visual_model
from cinema_signals import BONES
from viewer17 import blob
from g1_env import G1Env,ASSET

def add_case(root,case,m,d):
    record=prior(root,case,m,d)
    human=human_record(case)
    record['human']=public_human(human)
    if human:
        record['human']['raw']=blob(human['points'],'<f4')
    for tr,row in zip(record['tracks'],case['tracks']):
        stats=telemetry(root/row['path'],row)
        tr['mechanics']=blob(np.column_stack((stats.pop('com'),stats.pop('load'))),'<f4')
        tr.update(stats)
    return record

def build(source,output=None):
    source=Path(source).resolve()
    config=json.loads(source.read_text(encoding='utf-8-sig'))
    m=G1Env().model
    d=mj.MjData(m)
    model=visual_model(m)
    cases=[add_case(source.parent,c,m,d) for c in config['cases']]
    if not cases:raise ValueError('No comparison cases')
    payload=json.dumps(dict(cases=cases,model=model,bones=BONES,human_bones=HUMAN_BONES,license=(ASSET/'LICENSE').read_text(encoding='utf8')),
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
