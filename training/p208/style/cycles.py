"""Transfer individual training cycles using the unchanged G1 IK solver."""
from pathlib import Path
import os,sys,hashlib,json
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]))
from p207.teacher import build as b

def cycles():
    mj=b.mj
    m=mj.MjModel.from_xml_path(os.path.relpath(b.xml))
    assert m.nu==29 and np.array_equal(m.actuator_trnid[:,0],np.arange(1,30))
    rows=[];refs=[]
    prior=b.data
    try:
        for clip in ('07_04','07_05'):
            cs,desc=b.extract(clip)
            for i,(rel,pr,R,duty) in enumerate(cs):
                def data():
                    return b.filt(rel),b.filt(pr),b.filt(R),float(np.round(np.mean(duty)*b.N)/b.N),[desc]
                b.data=data
                d=mj.MjData(m);mj.mj_resetDataKeyframe(m,d,0);mj.mj_forward(m,d)
                t=b.target(m,d)
                q=b.solve(m,d,t)
                bad=0;errors=[]
                for k in range(len(q)):
                    d.qpos[:7]=t['root'][k];d.qpos[7:]=q[k]
                    mj.mj_forward(m,d)
                    bad+=int(any(0 not in m.geom_bodyid[c.geom] for c in d.contact))
                    errors.append(np.max(b.norm(t['ankles'][k]-d.xpos[[7,13]])))
                margin=float(np.minimum(q-m.jnt_range[1:,0],m.jnt_range[1:,1]-q).min())
                row=dict(name=clip,cycle=i,sha256=desc['sha256'],raw=desc['cycles'][i],
                         collisions=bad,margin=margin,max_ankle_error=float(max(errors)),
                         seam_rad=float(abs(q[-1]-q[0]).max()),period=b.period)
                assert np.isfinite(q).all() and margin>=0 and not bad
                print(row,flush=True);rows.append(row);refs.append(q)
    finally:
        b.data=prior
    assert len(refs)==4
    np.savez_compressed(D/'cycles.npz',q=np.stack(refs),period=b.period)
    (D/'cycles.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
if __name__=='__main__':cycles()
