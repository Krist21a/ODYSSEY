"""Reconstruct visual link poses from recorded MuJoCo state, not keyframe generation."""
from pathlib import Path
import xml.etree.ElementTree as et
import argparse, json
import numpy as np
import mujoco as mj
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from g1_env import G1Env, ASSET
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
    gallery=json.loads((folder/'gallery.json').read_text(encoding='utf8'))['cases']
    from field import layout
    titles=['PUSH DURING SINGLE SUPPORT','DOUBLE PUSH   /   LEFT ARC',
            'CURB   /   32 mm','SERVICE LANE   /   646 mm','LOW GRAVITY   /   4 m/s2','BRAKING   /   FAILURE']
    names=dict(old='P1.6 GAIT',joint='FEEDBACK',mixed='P1.7 FEEDBACK',
               low='LOW-G TUNED',ledge='CURB TUNED',tread='WIDE STEP')
    env=G1Env();m,d=env.model,env.data
    ids=[m.body(v[0]).id for v in links];offset=np.array([v[4] for v in links])
    for i,case in enumerate(gallery[:len(titles)]):
        for lane,item in enumerate(case['tracks'][::2]):
            ref=item['path'];r=item['row'];pol=r['policy']
            with np.load(folder/ref,allow_pickle=False) as tr:
                qpos=tr['qpos'];info=json.loads(str(tr['scenario']))
                assert np.allclose(np.diff(tr['time']),.02)
                meta=dict(gravity=info['g'],seed=case['seed'],n=len(qpos),policy=pol,reason=str(tr['reason']),source=ref,
                          event=titles[i],label=names[pol],lane=lane,events=info['pulses'],obstacles=layout(info['terrain']),
                          cmd_on=info['a'],cmd_off=info['b'],shift=[-.47,-.37,-.93,-.93,-.34,-.40][i])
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
    ap=argparse.ArgumentParser();ap.add_argument('--eval',type=Path,default=HERE/'run/eval')
    main(ap.parse_args().eval)
