"""Actuator-only bench trials. The operating hand stays attached to its unmodified 29-DoF free-base G1."""
import numpy as np
import mujoco as mj
import sys, json, hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from p116.cabinet import build,Monitor,DOOR_OPEN,LEVER_ON,STEP
from p20.arm.kinematic import Reach
def run(name='work',x=.285,y=-.12,resistance=1.,locked=False,gravity=9.81,save=None,**setup):
    m=build(x=x,y=y,resistance=resistance,locked=locked,gravity=gravity,**setup)
    d=mj.MjData(m);mj.mj_resetDataKeyframe(m,d,m.key('stand').id);mj.mj_forward(m,d)
    arm=Reach(m);mon=Monitor(m);armset=d.ctrl[22:].copy()
    init=d.ctrl.copy()
    # Meter-scale desired rubber edge paths, inverse kinematics on a separate shadow state.
    # The live data is advanced only by G1 servo dynamics.
    p0=arm.hand(d)[0]
    targets=[(35,p0),(58,[.133,-.238,.815]),(48,[.19,-.165,1.058]),
             (62,[.408,-.148,1.046]),(22,[.419,-.148,1.045]),
             (40,[.226,-.148,1.043]),(40,[.244,-.126,.947]),
             (64,[.414,-.126,.950]),(18,[.414,-.126,.951]),
             (46,[.186,-.176,.931]),(70,p0),(60,p0)]
    if name=='miss':targets=[(n,np.array(p)+[-.19,0,0]) if 2<=i<=8 else (n,p) for i,(n,p) in enumerate(targets)]
    if name=='abort':
        targets[7:9]=[(46,[.346,-.126,.953]),(8,[.348,-.126,.953])]
    if name=='lever_only':
        targets[2:6]=[(n,[.201,-.148,.911]) for n,p in targets[2:6]]
        targets[6:10]=[(n,[p[0],p[1],.912]) for n,p in targets[6:10]]
    if name=='weak':targets[7:9]=[(64,[.391,-.126,.95]),(18,[.392,-.126,.95])]
    if name=='overtravel':targets[7:9]=[(64,[.448,-.126,.95]),(18,[.449,-.126,.951])]
    state=[];ctrl=[];time=[];loads=[];hand=[]
    peak_depth=0.;hit_pairs=set()
    cabinet=set(int(j) for j in range(m.ngeom) if m.geom(j).name.startswith('cab_'))
    floor=int(m.geom('floor').id)
    pads=[set(int(j) for j in range(m.ngeom) if m.geom_bodyid[j]==m.body(s+'_ankle_roll_link').id) for s in ('left','right')]
    supports=[]
    prev=np.asarray(p0);alive=True;largest=0
    for i,(n,pos) in enumerate(targets):
        for j in range(n):
            t=(j+1)/n;t=t*t*(3-2*t)
            if name!='none' and 0<i<10:
                goal=prev+t*(np.asarray(pos)-prev)
                armset=arm.solve(d.qpos,armset,goal,0.,4)
                d.ctrl[22:]=armset
            elif i==10:
                if j==0:old=d.ctrl[22:].copy()
                d.ctrl[22:]=(1-t)*old+t*init[22:]
            for k in range(10):
                mj.mj_step(m,d);mon.step(d)
                loads.append([d.time,mon.door,mon.lever,mon.fd,mon.fl,mon.power,mon.opened])
                for h,(a,b) in enumerate(d.contact.geom):
                    if int(a) in cabinet:ob,body=int(a),int(b)
                    elif int(b) in cabinet:ob,body=int(b),int(a)
                    else:continue
                    hit_pairs.add((m.geom(ob).name,m.body(m.geom_bodyid[body]).name))
                    peak_depth=max(peak_depth,-float(d.contact.dist[h]))
            mj.mj_fwdPosition(m,d)
            touch={int(a if b==floor else b) for a,b in d.contact.geom if a==floor or b==floor}
            supports.append([bool(g&touch) for g in pads])
            state.append(np.r_[d.qpos,d.qvel]);ctrl.append(d.ctrl.copy());time.append(d.time);hand.append(arm.hand(d)[0])
            largest=max(largest,float(np.arccos(np.clip(1.-2*(d.qpos[4]**2+d.qpos[5]**2),-1.,1.))))
            if d.qpos[2]<.64 or largest>.52:alive=False;break
        if not alive:break
        prev=np.asarray(pos)
    assert not d.warning.number.any() and np.isfinite(d.qpos).all() and not np.any(d.xfrc_applied) and not np.any(d.qfrc_applied)
    L=np.array(loads);st=np.array(state);u=np.array(ctrl)
    assert (u[:,:22]==init[:22]).all()
    dual=np.array(supports)[-50:].all(axis=1).mean()
    maxspeed=float(np.linalg.norm(st[-50:,38:40],axis=1).max())
    clear=bool(len(st)>=50 and L[-500:,3:5].max()<.1 and np.max(np.asarray(hand)[-50:,0])<x-.06)
    stable=bool(alive and dual>.96 and maxspeed<.085 and np.min(1.-2.*(st[-50:,4]**2+st[-50:,5]**2))>np.cos(.15))
    r=dict(name=name,dt=STEP,gravity=gravity,x=x,y=y,resistance=resistance,locked=locked,alive=alive,
      dual=float(dual),max_end_speed=maxspeed,stable=stable,clear=clear,success=bool(mon.power and clear and stable),
      depth_mm=1000*peak_depth,body_pairs=sorted(hit_pairs),
      max_tilt_deg=float(np.degrees(largest)),peak_d=mon.peak_d,peak_l=mon.peak_l,door_max=L[:,1].max(),
      lever_max=L[:,2].max(),door_end=mon.door,lever_end=mon.lever,power=mon.power,t_on=mon.t_on,
      events=mon.events,hand_end=hand[-1].tolist(),duration=d.time,hash=hashlib.sha256(st.tobytes()+u.tobytes()+L.tobytes()).hexdigest())
    if save:
        np.savez_compressed(save,state=st,control=u,loads=L,time=np.asarray(time),hand=np.array(hand),support=np.array(supports),result=json.dumps(r))
    return r
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
