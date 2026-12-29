"""ODE/contacts run in MuJoCo. This script contains no optimization or training."""
from pathlib import Path
import csv, os, json, hashlib, sys
import numpy as np
import mujoco as mj

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
ASSET=Path("assets/unitree_g1")
P=Path('p1')
FPS=25
m=mj.MjModel.from_xml_path(str(ASSET/'scene.xml'))
assert m.nu==29 and m.nq==36 and m.nv==35 and m.opt.timestep==.002
assert np.array_equal(m.actuator_trnid[:,0],np.arange(1,30))
assert m.jnt_type[0]==mj.mjtJoint.mjJNT_FREE
d=mj.MjData(m)
skip=round(1/(FPS*m.opt.timestep))
feet=[m.body(s+'_ankle_roll_link').id for s in ('left','right')]
pelvis=m.body('pelvis').id
chest=m.body('torso_link').id
wrists=[m.body(s+'_wrist_yaw_link').id for s in ('left','right')]
def pose(knee=.0, ankle_bias=0, yaw=0, shoulders=(.2,.2),elbows=(1.28,1.28), spread=(.20,.20), wrist=(0,0),bend=0):
    cmd=m.key_ctrl[0].copy()
    cmd[[0,6]]=-knee*.5
    cmd[[3,9]]=knee
    cmd[[4,10]]=-knee*.5+ankle_bias
    cmd[12]=yaw
    cmd[14]=bend
    cmd[[15,22]]=shoulders
    cmd[[18,25]]=elbows
    cmd[[16,23]]=spread[0],-spread[1]
    cmd[[19,26]]=wrist[0],-wrist[1]
    return cmd

home=pose()
ready=pose(.18,.010,.08,(.12,.12),(.83,.86),(.235,.235),(.15,.15))
inspect=pose(.24,.022,.24,(-.15,.04),(.13,.63),(.30,.22),(.39,.09),.035)
offer=pose(.24,.035,.09,(-.17,-.17),(.16,.16),(.21,.21),(.38,.38),.025)
segments=[(0,home),(.4,home),(1.8,ready),(2.12,ready),(3.48,inspect),(4.32,inspect),
          (5.68,offer),(6.40,offer),(7.88,ready),(8.16,ready),(9.6,home),(10.,home)]
def ref(t,mode):
    if mode=='stand':return home
    for (t0,a),(t1,b) in zip(segments,segments[1:]):
        if t<=t1:
            u=max(0.,(t-t0)/(t1-t0))
            return a+(b-a)*u**3*(10-15*u+6*u**2)
    return home

def run(mode='motion',g=9.81,pulse=0,duration=10,save=False):
    m.opt.gravity[2]=-g
    mj.mj_resetDataKeyframe(m,d,0)
    mj.mj_step(m,d,nstep=500)
    mj.mj_forward(m,d)
    orig=d.xpos[feet].copy()
    initial=d.qpos.copy()
    history=[]
    body=[]
    ctrl=[]
    rows=[]
    contact=np.zeros(6)
    for i in range(round(duration/m.opt.timestep)+1):
        t=i*m.opt.timestep
        d.ctrl[:]=ref(t,mode)
        d.qfrc_applied[:]=0
        if 4.<=t<4.1:
            d.qfrc_applied[0]=pulse/.05*np.sin(np.pi*(t-4.+.001)/.1)**2
        mj.mj_forward(m,d)
        z=d.xpos[pelvis,2]
        theta=np.arccos(np.clip(d.xmat[pelvis,8],-1,1))
        slip=np.linalg.norm(d.xpos[feet,:2]-orig[:,:2],axis=1).max()
        load=[0.,0.]
        other=0
        for j,c in enumerate(d.contact):
            ids=m.geom_bodyid[c.geom]
            if 0 not in ids:continue
            b=int(ids.max())
            if b in feet:
                mj.mj_contactForce(m,d,j,contact)
                load[feet.index(b)]+=contact[0]
            else:other+=1
        err=np.abs(d.qpos[7:]-d.ctrl)
        sat=np.abs(d.actuator_force)/m.actuator_forcerange[:,1]
        overshoot=np.maximum(m.jnt_range[1:,0]-d.qpos[7:],d.qpos[7:]-m.jnt_range[1:,1]).max()
        history.append([t,z,theta*180/np.pi,slip*1000,*load,other,err.max(),sat.max(),max(0.,overshoot),d.qpos[0],d.qpos[1],d.qfrc_applied[0],np.dot(abs(d.actuator_force),abs(d.qvel[6:])),d.subtree_com[pelvis,0],d.subtree_com[pelvis,1]])
        if save and i%skip==0:
            body.append(np.c_[d.xpos,d.xquat])
            ctrl.append(d.ctrl.copy())
            rows.append(d.qpos.copy())
        if i<round(duration/m.opt.timestep):mj.mj_step(m,d)
    v=np.asarray(history)
    assert np.isfinite(v).all() and not any(w.number for w in d.warning)
    result=dict(mode=mode,gravity=g,impulse_Ns=pulse,seconds=duration,steps=len(v)-1,
        min_pelvis_z_m=v[:,1].min(),max_tilt_deg=v[:,2].max(),max_ankle_xy_drift_mm=v[:,3].max(),
        both_feet_fraction=float(np.mean(np.min(v[:,4:6],axis=1)>5)),nonfoot_floor_samples=int(v[:,6].sum()),
        max_joint_error_rad=v[:,7].max(),max_torque_utilization=v[:,8].max(),joint_limit_excess_rad=v[:,9].max(),
        x_range_m=[v[:,10].min(),v[:,10].max()],terminal_base_drift_mm=float(1000*np.linalg.norm(initial[:3]-d.qpos[:3])),
        measured_impulse_Ns=float(v[:,12].sum()*.002),absolute_joint_work_J=float(v[:-1,13].sum()*.002))
    result['pass']=bool(result['min_pelvis_z_m']>.70 and result['max_tilt_deg']<12 and result['max_ankle_xy_drift_mm']<20 and result['both_feet_fraction']>=.98 and result['nonfoot_floor_samples']==0 and result['joint_limit_excess_rad']<.01 and result['terminal_base_drift_mm']<25 and result['max_torque_utilization']<.99)
    if save:
        np.savetxt(P/'telemetry.csv',v,delimiter=',',fmt='%.9g',comments='',header='t_s,pelvis_z_m,tilt_deg,max_ankle_xy_drift_mm,left_N,right_N,other_floor_contacts,max_error_rad,max_torque_ratio,limit_overrun_rad,base_x_m,base_y_m,push_N,abs_joint_power_W,com_x_m,com_y_m')
        np.savez_compressed(P/'motion.npz',body=np.array(body),qpos=np.array(rows),ctrl=np.array(ctrl),t=v[::skip,0],
            names=np.array([m.body(i).name for i in range(m.nbody)]),parent=m.body_parentid,
            joints=np.array([m.actuator(i).name for i in range(m.nu)]))
        with (P/'commands.csv').open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f);w.writerow(['t_s']+[m.actuator(i).name for i in range(m.nu)])
            for tick,u in zip(v[::skip,0],ctrl):w.writerow([tick,*u])
        for i in [0,48,95,150,250]:
            print('frame',i+1,'xyz',np.asarray(body[i])[[1,chest,*wrists],:3].round(3).tolist())
    print('check',mode,g,pulse,'tilt',round(result['max_tilt_deg'],2),'drift',round(result['max_ankle_xy_drift_mm'],2),'torque%',round(100*result['max_torque_utilization'],1),'end mm',round(result['terminal_base_drift_mm'],2),result['pass'])
    return result

if __name__=='__main__':
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    lock=json.loads(Path('assets/sources.json').read_text())
    assert all(sha(ASSET/k)==v for k,v in lock['sha256'].items())
    tests=[run(save=True),run('stand'),run(g=4.)]
    for J in [2,-2,4,-4,7,-7]:tests.append(run(pulse=J))
    meta=dict(mujoco=mj.__version__,source=lock['url'],files_checked=len(lock['sha256']),model_dof=m.nu,
        total_kg=m.body_mass.sum(),freebase=True,dt_s=m.opt.timestep,fps=FPS,frames=251,initial_settle_s=1,
        tests=tests, hashes={k:sha(P/k) for k in ['motion.npz','telemetry.csv','commands.csv','commission.py']})
    (P/'validation.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
