"""Exact same 25 Hz states and pinhole camera for the two renderers. Zero retiming."""
import json,sys,math,hashlib
from pathlib import Path
import numpy as np
import mujoco as mj
F=Path(__file__).resolve().parent
T=F.parents[1]
sys.path[:0]=[str(T/'p20'),str(T/'p114/source'),str(T)]
from p116.cabinet import build
from extract import visual
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def world():
    cfg=read(F/'take.json');a=cfg['case']
    assert sha(F/'take.npz')==cfg['source_sha256']
    x=a['dist']+.285;y=a['side']-.120
    m=build(x=x,y=y,resistance=a['resistance'],gravity=a['g'])
    return cfg,x,y,m,mj.MjData(m)
W,H=1920,804
def optics(i,x,y):
    t=i/25.
    def blend(a,b):
        s=float(np.clip((t-a)/(b-a),0.,1.));return s*s*(3-2*s)
    if i<106:
        u=t/4.24
        eye=(.93+1.27*u,-1.94-.49*u,.235+.47*u)
        look=(.018+1.39*u,.0,.425+.21*u)
        lens=31.-6.*u
    elif i<228:
        u=(i-106)/122
        eye=(x-2.63+.89*u,y-2.22+.43*u,1.15+.215*u)
        look=(x-.35+.16*u,y+.054,.743+.24*u)
        lens=32.+5.9*u
    elif i<402:
        u=(i-228)/174.
        # The right palm and both mechanical hinges occupy the optical centre.
        eye=(x-.677+.134*u,y-.893+.225*u,1.247-.103*u)
        look=(x-.039+.091*u,y-.012,1.053-.084*blend(11.60,13.13))
        lens=38.8+3.8*u
    else:
        u=blend(16.08,23.72)
        eye=(x-1.64+.06*u,y-2.28-6.36*u,1.132+.38*u)
        look=(x-.13+.99*u,y+.16+1.333*u,.843+1.48*u)
        lens=26.85-5.55*u
    return dict(i=i,eye=eye,look=look,up=[0,0,1],vfov=math.degrees(2*math.atan(36*H/(2*lens*W))))
def export():
    cfg,x,y,m,d=world()
    links=visual();idx=[m.body(r[0]).id for r in links];offset=np.array([r[4] for r in links])
    gs=[k for k in range(m.ngeom) if m.geom(k).name.startswith('cab_')]
    with np.load(F/'take.npz') as a:
        qs=a['qpos'][0:-1:2];on=a['power2'][0:-1:20,1]
        assert len(qs)==len(on)==625 and on.any() and not on[0]
    body=np.zeros((625,35,7));props=np.zeros((625,len(gs),7));frames=[]
    for i,q in enumerate(qs):
        d.qpos[:]=q;mj.mj_fwdPosition(m,d)
        body[i,:,:3]=d.xpos[idx]+np.einsum('nij,nj->ni',d.xmat[idx].reshape(-1,3,3),offset)
        body[i,:,3:]=d.xquat[idx]
        props[i,:,:3]=d.geom_xpos[gs]
        for j,k in enumerate(gs):mj.mju_mat2Quat(props[i,j,3:],d.geom_xmat[k])
        frames.append(optics(i,x,y))
    assets=[dict(name=m.geom(k).name,kind='box' if m.geom_type[k]==mj.mjtGeom.mjGEOM_BOX else 'cylinder',
                 size=m.geom_size[k].tolist(),color=m.geom_rgba[k].tolist()) for k in gs]
    at=int(np.argmax(on));assert at==math.ceil(cfg['extended']['power_on']*25.)
    plan=dict(fps=25,n=625,title_frames=50,cabinet=[x,y,0.],origin=[-4.32,8.86,.0012],width=W,height=H,
        wipe=[293,310,360,377],power_frame=at,power_time=cfg['extended']['power_on'],frames=frames,
        scene=assets,links=links,source_sha256=sha(F/'take.npz'))
    (F/'plan.json').write_text(json.dumps(plan,indent=1),encoding='utf8')
    np.savez_compressed(F/'rig.npz',body=body,props=props,power=on)
    print('First light',x,y,'frame',at,'at',at/25,'s',len(gs),'fixture pieces')
if __name__=='__main__':export()
