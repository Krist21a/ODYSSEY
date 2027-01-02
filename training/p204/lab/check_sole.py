"""Check Jacobian-based meter against a rigid velocity cross product at all contacts."""
from pathlib import Path
import sys,time,json
import numpy as np
import mujoco as mj
T=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(T))
from p202.lab.force import origin,load
from p204.lab.sole import FootMeter,tangent_speed

def test(a):
    m,d,feet,_=origin(json.loads(str(a['scenario'])))
    meter=FootMeter(m,feet)
    rows=[]
    err=delta=count=elapsed=0
    for u in a['ctrl'][1:]:
        d.ctrl[:]=u
        for j in range(10):
            mj.mj_step(m,d)
            ts=time.perf_counter()
            rows.append(meter.step(d))
            elapsed+=time.perf_counter()-ts
            for c in d.contact:
                if meter.floor not in c.geom or c.efc_address<0: continue
                g=c.geom[1] if c.geom[0]==meter.floor else c.geom[0]
                if g not in meter.idx:continue
                b=m.geom_bodyid[g]
                v=d.cvel[b]
                r=d.subtree_com[m.body_rootid[b]]
                true=np.linalg.norm((v[3:]+np.cross(v[:3],c.pos-r))[:2])
                center=np.linalg.norm((v[3:]+np.cross(v[:3],d.geom_xpos[g]-r))[:2])
                calc=tangent_speed(c,d.efc_vel,meter.pyr)
                err=max(err,abs(calc-true))
                delta=max(delta,abs(calc-center))
                count+=1
        mj.mj_fwdPosition(m,d)
    print(dict(count=count,max_speed_error_m_s=float(err),max_center_difference_m_s=float(delta),us_per_step=elapsed/len(rows)*1e6,**meter.summary(a['com'][-1,0]-a['com'][0,0])))
    assert err<1e-9 and delta>1e-4 and np.isfinite(rows).all()
if __name__=='__main__':test(load(T/'p203/run/test/traces/2108311_P203.npz'))
