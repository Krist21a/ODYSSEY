"""Independent extraction audit for the four shot windows."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
from xml.etree import ElementTree
BASE=Path(__file__).resolve().parents[1]
TRAIN=BASE.parent
sys.path.insert(0,str(TRAIN))
from g1_env import G1Env,ASSET
import mujoco as mj
def derive():
    model=G1Env().model
    d=mj.MjData(model)
    tree=ElementTree.parse(ASSET/'g1.xml')
    mp={g.get('name',Path(g.get('file')).stem):g.get('file') for g in tree.findall('asset/mesh')}
    ls=[]
    for b in tree.findall('.//worldbody//body'):
        for v in b.findall("geom[@class='visual']"):
            t=v.get('mesh')
            ls.append([b.get('name'),t,mp[t],v.get('material','metal'),np.fromstring(v.get('pos','0 0 0'),sep=' ').tolist()])
    ids=[model.body(a[0]).id for a in ls]
    offset=np.array([a[4] for a in ls])
    body=np.zeros((700,35,7));out={}
    for a,b,first,seed,policy in [(75,175,40,9760000,'transfer'),(175,275,24,9133012,'p113'),(275,475,0,9113019,'p113'),(475,650,46,9143002,'p113')]:
        table=TRAIN/'p113'/('run/eval' if policy=='p113' else 'film/transfer')
        path=table/'traces'/f'{seed}_{policy}.npz'
        r=next(r for r in json.loads((table/'episodes.json').read_text('utf8')) if r['family']==policy and r['seed']==seed)
        with np.load(path,allow_pickle=False) as z:
            assert str(z['policy'])==policy
            assert r['hash']==hashlib.sha256(b''.join(z[k].tobytes() for k in ('qpos','qvel','ctrl'))).hexdigest()
            ticks=first+np.arange(b-a)*2
            for k in ('qpos','qvel','ctrl','contact','load','com','feet','push'):
                x=z[k]
                if k not in out:out[k]=np.zeros((700,*x.shape[1:]),dtype=x.dtype)
                out[k][a:b]=x[ticks]
            for i,q in enumerate(out['qpos'][a:b],a):
                d.qpos[:]=q
                mj.mj_kinematics(model,d)
                body[i,:,:3]=d.xpos[ids]+np.einsum('ijk,ik->ij',d.xmat[ids].reshape(-1,3,3),offset)
                body[i,:,3:]=d.xquat[ids]
        print(a,b,seed,first,int(ticks[-1]),r['reason'],flush=True)
    out['body']=body
    return out,json.dumps(ls)
def audit():
    truth,links=derive()
    source=BASE/'source/takes.npz'
    np.savez_compressed(BASE/'shot/independent.npz',**truth,links=links)
    if not source.exists():return
    table={}
    with np.load(source) as z:
        for k,v in truth.items():
            diff=np.abs(v[75:650].astype(float)-z[k][75:650])
            table[k]=diff.max()
            assert diff.max()<1.e-5,(k,diff.max())
    print(table)
    (BASE/'shot/source_check.json').write_text(json.dumps(table),encoding='utf8')
if __name__=='__main__':audit()
