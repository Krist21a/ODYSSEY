"""Reconstruct visual link poses from recorded MuJoCo state, not keyframe generation."""
from pathlib import Path
import xml.etree.ElementTree as et
import argparse, json
import numpy as np
import mujoco as mj
from g1_env import G1Env, ASSET
CASES=[(9.81,900000),(9.81,900007),(4,900008),(4,900016),(4,900020)]
agents=['fixed','initial','trained']
def main(folder):
    src=et.parse(ASSET/'g1.xml')
    paths={m.get('name',Path(m.get('file')).stem):m.get('file') for m in src.findall('asset/mesh')}
    links=[]
    for b in src.findall('.//worldbody//body'):
        for visual in b.findall("geom[@class='visual']"):
            assert visual.get('quat','1 0 0 0')=='1 0 0 0'
            tag=visual.get('mesh')
            links.append([b.get('name'),tag,paths[tag],visual.get('material','metal'),np.fromstring(visual.get('pos','0 0 0'),sep=' ').tolist()])
    assert len(links)==35
    poses=[];metadata=[]
    for g,seed in CASES:
        env=G1Env(gravity=g);m,d=env.model,env.data
        ids=[m.body(v[0]).id for v in links];offset=np.array([v[4] for v in links])
        for pol in agents:
            ref='traces/g'+str(g)+'_'+str(seed)+'_'+pol+'.npz'
            with np.load(folder/ref,allow_pickle=False) as tr:
                qpos=tr['qpos'];info=json.loads(str(tr['scenario']))
                assert np.allclose(np.diff(tr['time']),.02)
                meta=dict(gravity=g,seed=seed,n=len(qpos),policy=pol,reason=str(tr['reason']),source=ref,
                          onset=info['push_start'],end=info['push_start']+info['push_steps'])
            frames=[]
            for q in qpos:
                d.qpos[:]=q;mj.mj_kinematics(m,d)
                x=d.xpos[ids]+np.einsum('nij,nj->ni',d.xmat[ids].reshape(-1,3,3),offset)
                frames.append(np.concatenate((x,d.xquat[ids]),axis=1))
            meta['offset']=len(poses);metadata.append(meta)
            poses.extend(frames)
    np.savez_compressed(folder/'poses.npz',links=json.dumps(links),table=json.dumps(metadata),pose=np.array(poses))
    print('baked',len(poses),'poses from',len(metadata),'traces')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--eval',type=Path,default=Path('runs/trial/eval'))
    main(ap.parse_args().eval)
