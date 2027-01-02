"""Extract MuJoCo visuals for the P1.8 movie, retaining every 50 Hz control sample."""
from pathlib import Path
import argparse,json,math
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from cinema_signals import HERE,memory,G1Env
from g1_env import ASSET
from field import layout
from p17e import cinema as base

def extract(folder):
    src=ET.parse(ASSET/'g1.xml')
    paths={v.get('name',Path(v.get('file')).stem):v.get('file') for v in src.findall('asset/mesh')}
    links=[]
    for body in src.findall('.//worldbody//body'):
        for geom in body.findall("geom[@class='visual']"):
            assert geom.get('quat','1 0 0 0')=='1 0 0 0'
            tag=geom.get('mesh')
            links.append([body.get('name'),tag,paths[tag],geom.get('material','metal'),
                          np.fromstring(geom.get('pos','0 0 0'),sep=' ').tolist()])
    assert len(links)==35
    cases=json.loads((folder/'movie.json').read_text(encoding='utf-8-sig'))['cases']
    movie=folder/'video.json'
    film=json.loads(movie.read_text(encoding='utf8')) if movie.exists() else None
    env=G1Env()
    m,d=env.model,env.data
    ids=[m.body(v[0]).id for v in links]
    offset=np.array([v[4] for v in links])
    poses=[]
    metadata=[]
    count=0
    for j,case in enumerate(cases):
        view=case.get('view','oblique')
        upper=case.get('upper',False) or view=='upper'
        request=dict(case,view='oblique' if view=='upper' else view,close=case.get('close',False) and not upper)
        ts,cam,ticks,_=base.clip_info(folder,request)
        phases,_,_=memory(folder,case,m,d)
        start,end=ticks[0],ticks[-1]
        slow=bool(case.get('slow',False))
        repeat=2 if slow else 1
        hold=max(0,round(25.*case.get('hold_s',1.)))
        if film:
            chapter=film['chapters'][j]
            assert chapter['frames']==ticks and chapter['seed']==case['seed']
            assert [t['digest'] for t in ts]==[r['sha256'] for r in chapter['tracks']]
            hold=int(chapter['hold'])
        # Regular sections retain the 50 Hz samples between MP4 frames. Half-speed
        # sections display each measured pose twice. Terminal holds match the film.
        length=2*(len(ticks)+hold)
        source_tick=np.minimum(end,start+np.arange(length)//repeat)
        cue_marks=[[max(0,a-start)*repeat,min(length-1,(b-start)*repeat-1),name]
                   for a,b,name in phases if a<=end and b>start]
        cue_marks[-1][1]=length-1
        ref=ts[0]['reference'][start:end+1,:2]
        center=(ref.max(axis=0)+ref.min(axis=0))/2
        selected=base.frame_choice(case,ticks,ts)
        phi=math.radians(90-cam['azimuth'])
        if ts[0]['s']['terrain']!='flat':phi=0.
        scene=dict(seed=case['seed'],title=case['title'],event=case.get('event') or f'MOTION {j+1:02d}',
                   phases=cue_marks,first=start,final=end,repeat=repeat,hold25=hold,slow=slow,
                   still=(selected-start)*repeat,n=length,display_yaw=phi,shift=(-center).tolist())
        for lane,t in enumerate(ts):
            s=t['s']
            row=t['row']
            caption='P1.8   /   MIMIC' if lane else ('P1.8   /   HARD CUT' if '硬切' in row['label'] else 'P1.7E   /   BASELINE')
            item=dict(scene,lane=lane,policy=row['label'],label=caption,
                      reference=t['reference'][-1].tolist(),finished=t['end']<=end,events=s.get('pulses',[]),segments=s.get('segments',[]),
                      gravity=s['g'],result=row['result'],passed=bool(row['pass']),fall=t['fall'] and t['end']<=end,
                      source=row['path'],sha256=t['digest'],obstacles=layout(s['terrain']),offset=len(poses),
                      observed_until=max(0,min(t['end'],end)-start)*repeat)
            metadata.append(item)
            last=-1
            for tick in source_tick:
                i=min(int(tick),t['end'])
                if i!=last:
                    d.qpos[:]=t['qpos'][i]
                    mj.mj_kinematics(m,d)
                    x=d.xpos[ids]+np.einsum('nij,nj->ni',d.xmat[ids].reshape(-1,3,3),offset)
                    frame=np.concatenate((x,d.xquat[ids]),axis=1)
                    last=i
                poses.append(frame)
        count+=length
    if film:assert count==film['frames']*2
    np.savez_compressed(folder/'poses.npz',links=json.dumps(links),table=json.dumps(metadata,ensure_ascii=False),
                        pose=np.array(poses))
    print('Paired samples:',count,'traces:',len(metadata),'matched MP4:',bool(film))

if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--eval',type=Path,default=HERE/'run/eval')
    extract(arg.parse_args().eval.resolve())
