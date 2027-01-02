"""Extract MuJoCo visuals for the P1.10 G1 comparison, retaining every 50 Hz control sample."""
from pathlib import Path
import argparse,json,math
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from common110 import *
from g1_env import G1Env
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
    scenes=[(5812209,'倾身受推后继续示意',.40),(2884501,'调整落脚后收手与前探',-.32),
            (5812216,'双手收拢后换左手前探',.95),(5812204,'共同完成的回合',.36),
            (5782200,'连续动作与中停重启',-.28),(5812202,'失败回合，刹车时受推',.62)]
    mapping={(r['seed'],r['family']):r for r in load(folder/'episodes.json')}
    env=G1Env()
    m,d=env.model,env.data
    ids=[m.body(v[0]).id for v in links];offset=np.array([v[4] for v in links])
    poses=[];table=[]
    for seed,title,phi in scenes:
        for lane,k in enumerate(FAMILIES):
            path=folder/f'traces/{seed}_{k}.npz'
            row=mapping[seed,k]
            with np.load(path) as z:
                q=z['qpos'];ref=z['reference'];s=json.loads(str(z['scenario']))
                assert hashlib.sha256(q.tobytes()+z['qvel'].tobytes()+z['ctrl'].tobytes()).hexdigest()==row['hash']
                step=None
                if k=='p110' and row.get('step_adjusted'):
                    i=row['step_t'];leg=0 if row['step_foot']=='left' else 1
                    with np.load(folder/f'traces/{seed}_{k}_control.npz') as other:
                        step=dict(frame=i,actual=z['feet'][i,leg,:2].tolist(),unforced=other['feet'][row['step_ref_t'],leg,:2].tolist())
            center=.5*(ref[:,:2].max(axis=0)+ref[:,:2].min(axis=0))
            marks=[[int(a),int(b)-1,CUES[c]] for a,b,c in s.get('cues',[])]
            length=s['n']+26
            table.append(dict(seed=seed,title=title,event='STEP RESPONSE',step=step,phases=marks,first=0,final=s['n'],repeat=1,
                slow=False,still=133 if seed==5812209 else 30,n=length,display_yaw=phi,shift=(-center).tolist(),lane=lane,
                policy=k,label=['P1.8   /   MIMIC','P1.9   /   GAIT','P1.10   /   RECOVERY'][lane],reference=ref[-1].tolist(),
                finished=True,events=s.get('pulses',[]),segments=s['segments'],gravity=s['g'],result=row['reason'].upper(),
                passed=bool(row['precise']),fall=not row['alive'],source=path.name,sha256=digest(path),obstacles=[],offset=len(poses),observed_until=len(q)-1))
            for pose in q:
                d.qpos[:]=pose
                mj.mj_kinematics(m,d)
                x=d.xpos[ids]+np.einsum('nij,nj->ni',d.xmat[ids].reshape(-1,3,3),offset)
                frame=np.concatenate((x,d.xquat[ids]),axis=1)
                poses.append(frame)
            poses.extend([frame]*(length-len(q)))
    np.savez_compressed(folder/'poses.npz',links=json.dumps(links),table=json.dumps(table,ensure_ascii=False),pose=np.array(poses))
    print('Verified source poses',len(poses),'for',len(scenes),'3-robot comparisons')
if __name__=='__main__':extract(TEST)
