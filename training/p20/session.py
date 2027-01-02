"""FIRST LIGHT. A continuous dynamic trial, including approach, manipulation, disengagement and dwell."""
from walk20 import *
from cases import scenario
from functools import lru_cache
from types import SimpleNamespace
@lru_cache(maxsize=2)
def shape(g):
    from p116.cabinet import build
    return build(gravity=g)
def load_world(case):
    from p116.cabinet import build,Monitor
    x,y=case['dist']+.285,case['side']-.120
    m=build(x=x,y=y,resistance=case['resistance'],locked=case['locked'],gravity=case['g'])
    d=mj.MjData(m)
    assert (m.nq,m.nv,m.nu)==(38,37,29) and m.opt.timestep==.002 and m.jnt_type[0]==mj.mjtJoint.mjJNT_FREE
    assert m.joint('door').qposadr[0]==36 and m.joint('lever').qposadr[0]==37
    k=m.key('stand').id
    feet=np.array([np.flatnonzero((m.geom_bodyid==m.body(n+'_ankle_roll_link').id)&(m.geom_type==mj.mjtGeom.mjGEOM_SPHERE)) for n in ['left','right']])
    assert feet.shape==(2,4)
    m.geom_friction[feet,0]=case['mu']
    mj.mj_resetDataKeyframe(m,d,k)
    if case.get('jitter',True):
        rng=np.random.default_rng(int(case['seed']))
        mj.mju_quatIntegrate(d.qpos[3:7],rng.uniform(-.008,.008,3),1.)
        d.qpos[7:36]+=rng.uniform(-.004,.004,29)
        d.qvel[3:6]=rng.uniform(-.018,.018,3)
    mj.mj_fwdPosition(m,d)
    d.qpos[2]+=.00004-np.min(d.geom_xpos[feet,2]-m.geom_size[feet,0])
    mj.mj_forward(m,d)
    return m,d,Monitor(m),feet,x,y
def feet_down(m,d,feet):
    ct=d.contact.geom
    f=int(m.geom('floor').id)
    touched=np.zeros(m.ngeom,dtype=bool)
    touched[ct[ct[:,0]==f,1]]=True;touched[ct[ct[:,1]==f,0]]=True
    return touched[feet]
def fingerprint(data):
    h=hashlib.sha256()
    for k in ('qpos','qvel','ctrl','contacts2','device2','power2'):h.update(np.ascontiguousarray(data[k]).tobytes())
    return h.hexdigest()
def timing(v):
    v=np.asarray(v)
    return dict(calls=len(v),p50_ms=float(np.median(v)),p99_ms=float(np.percentile(v,99)),max_ms=float(v.max()),over_20ms=int(sum(v>20.)))
def episode(case,family='transfer',speed=.345,params=None,dest=None,limit=12.,dry=False,tail=74):
    if not dry:from p20.arm.servo import Arm
    m,d,mon,feet,x,y=load_world(case)
    mode=case['mode']
    ctrl=control(family,m,d)
    st=view(d);q=d.qpos;u=d.qvel;stand=m.key_ctrl[m.key('stand').id]
    lower,upper=m.actuator_ctrlrange.T
    dist=case['dist'];side=case['side']
    plan=Approach((dist,side),speed,brake=.33,lead=.005 if dist else 0.)
    if not dist:plan.stop=0
    arm=None;docked=False
    fdmax=flmax=0.;first_d=first_l=first_p=first_o=end=begin=None
    commands=[];motors=[];actors=[];states=[];joints=[];footlog=[];ctlog=[];stages=[];com=[]
    residuals=[];surface=[];penetration=[];other=[]
    positions=[];times=[];forces=[];angles=[];powerlog=[]
    tips=[m.body(n+'_wrist_yaw_link').id for n in ('left','right')]
    start=time.perf_counter()
    fixture=np.array([m.geom(j).name.startswith('cab_') for j in range(m.ngeom)])
    hands=set(m.geom(n+'_palm').id for n in ['right','left'])
    dockerr=None;dock_snapshot=None
    timings=[];cycles=[]
    def sample(phase,v,w,base_target):
        states.append(q.copy());joints.append(u.copy());commands.append(d.ctrl.copy());actors.append(base_target.copy())
        motors.append(d.actuator_force.copy());times.append((d.time,v,w))
        ctlog.append(feet_down(m,d,feet))
        footlog.append(d.geom_xpos[feet].copy())
        com.append(d.subtree_com[1].copy());positions.append(d.xpos[tips].copy());stages.append(phase)
    def measure():
        forces.append((mon.fd,mon.fl));angles.append(tuple(d.qpos[36:38]));powerlog.append((mon.opened,mon.power))
    sample('init',0.,0.,d.ctrl);measure()
    err=np.zeros(3)
    wait=74 if dist else 70
    max_ticks=int((dist/max(.15,speed)+limit+4.)/DT)
    if params is None:params=np.zeros(6)
    p=np.zeros(6) if hasattr(params,'predict') else np.asarray(params,float).copy()
    pred=None
    for i in range(max_ticks):
        start_tick=time.perf_counter_ns()
        v,w=plan.command(q)
        if plan.stop<0:phase='approach' if i<25 or v>=speed*.98 else 'brake'
        else:phase='settle'
        base_target=policy_target(ctrl,st,stand,v,w);ac=base_target
        if plan.stop>=0 and i>=plan.stop+wait:
            if begin is None:
                begin=i;err=np.array([q[0]-dist,q[1]-side,yaw(q)])
                dockerr=float(np.linalg.norm(err[:2]))
                docked=bool(dockerr<.060 and abs(err[2])<.18 and tilt(q)<.15 and np.linalg.norm(u[:2])<.10)
                if hasattr(params,'predict'):p=params.predict(err)
                if not dry:arm=Arm(m,d,mon,x-(.155 if mode=='near' else 0.),y,p[:6].copy())
            if dry or mode=='idle':
                phase=mode
                if end is None and (i-begin>=255 or mode=='abort'):end=i
            else:
                if mode=='abort' and first_o is not None:arm.abort=True
                if hasattr(params,'adapt'):arm.params[:]=params.adapt(p,arm.phase,mon)
                ac=arm.act(base_target.copy())
                phase=arm.phase
                if arm.done and end is None:end=i
        d.ctrl[:]=np.clip(ac,lower,upper)
        residuals.append(arm.params.copy() if arm is not None else np.zeros(6))
        timings.append((time.perf_counter_ns()-start_tick)/1e6)
        for j in range(10):
            mj.mj_step(m,d);mon.step(d)
            measure()
            pairs=d.contact.geom
            if d.ncon>0:
                ids=np.flatnonzero(fixture[pairs].any(axis=1))
                for k in ids:
                    a0,a1=map(int,pairs[k])
                    obj,link=(a0,a1) if fixture[a0] else (a1,a0)
                    if fixture[link]:continue
                    z=np.zeros(6);mj.mj_contactForce(m,d,k,z)
                    surface.append([10*i+j+1,obj,link,*d.contact.pos[k],d.contact.dist[k],*z[:3]])
                    penetration.append(d.contact.dist[k])
                    if link not in hands:other.append(z[0])
            if mon.fd>fdmax:fdmax=mon.fd
            if mon.fl>flmax:flmax=mon.fl
            if first_d is None and mon.fd>.1:first_d=round(d.time,3)
            if first_l is None and mon.fl>.1:first_l=round(d.time,3)
            if first_p is None and mon.power:first_p=round(d.time,3)
            if first_o is None and mon.opened:first_o=round(d.time,3)
        mj.mj_fwdPosition(m,d)
        sample(phase,v,w,base_target)
        cycles.append((time.perf_counter_ns()-start_tick)/1e6)
        if fall(q) or (end is not None and i-end>=tail) or (begin is not None and i-begin>=round(limit/.02)+max(0,tail-74)):break
        if dry and begin is not None:break
    assert not d.warning.number.any() and np.isfinite(q).all() and abs(d.time-DT*(i+1))<1.e-7
    assert not np.any(d.xfrc_applied) and not np.any(d.qfrc_applied)
    down=np.array(ctlog);feetxyz=np.array(footlog);a=np.array(states);vel=np.array(joints);F=np.array(forces);D=np.array(angles)
    active=down[:-1]&down[1:]
    slip=(np.linalg.norm(np.diff(feetxyz[:,:,:,:2],axis=0),axis=-1)*active).sum(2)/np.maximum(active.sum(2),1)
    hold=50
    posture=float(np.max([tilt(k) for k in a[-hold:]]))
    dual=float(np.mean(down[-hold:].any(2).all(1)))
    maxspeed=float(np.linalg.norm(vel[-hold:,:2],axis=1).max())
    stable=bool(not fall(q) and len(states)>hold and posture<.15 and dual>=.96 and maxspeed<.085)
    clear=bool(np.max(F[-hold*10:])<.1 and np.max(np.array(positions)[-hold:,:,0]) < x-.055)
    sequence=all(t is not None for t in (first_d,first_o,first_l,first_p)) and first_d<first_o<=first_l<first_p
    armed=bool(mon.power and sequence and mon.opened)
    ok=bool(docked and end is not None and i-end>=hold and armed and clear and stable)
    arrays=dict(qpos=a,qvel=vel,ctrl=np.array(commands),nominal=np.array(actors),actuator_force=np.array(motors),
        feet=feetxyz,contact=down,wrists=np.array(positions),com=np.array(com),
        commands=np.array(times)[:,1:],time=np.arange(i+2)*DT,phase=np.array(stages),residual=np.array(residuals),
        fixture_contacts=np.array(surface).reshape(-1,10),
        contacts2=F,device2=D,power2=np.array(powerlog,bool),time2=np.arange(len(F))*.002)
    result=dict(seed=case['seed'],group=case['group'],mode=mode,family=family,speed=speed,gravity=case['g'],steps=i+1,
        duration=round(d.time,3),elapsed=round(time.perf_counter()-start,4),arrival=docked,position_error=dockerr,err=err.tolist(),
        approach_done=(None if plan.stop<0 else .02*plan.stop),operation_start=(None if begin is None else .02*begin),
        door_contact=first_d,door_open=first_o,lever_contact=first_l,power_on=first_p,
        end_sec=None if end is None else .02*end,power=bool(mon.power),opened=bool(mon.opened),touched=bool(first_l),
        done=end is not None,cleared=clear,stable=stable,success=ok,fall=bool(fall(q)),
        false_on=bool(mon.power and (not sequence or mode!='work' or case['locked'])),door_peak_N=fdmax,lever_peak_N=flmax,
        door_max_rad=float(D[:,0].max()),lever_max_rad=float(D[:,1].max()),door_final_rad=D[-1,0],lever_final_rad=D[-1,1],
        tilt_max_deg=max(math.degrees(tilt(r)) for r in a),tilt_end_deg=math.degrees(posture),end_speed_max=maxspeed,
        end_double_support=dual,slip_mm=500.*slip.sum(),contact_impulse_Ns=F.sum()*.002,
        control=timing(timings),cycle=timing(cycles),parameters=p.tolist(),events=mon.events,
        extra_impact_N=float(max(other,default=0.)),max_depth_mm=float(-1000.*min([0.,*penetration])),
        arm_work=float(np.sum(np.abs(np.array(motors)[:,22:29]*vel[:,28:35]))*.02),tail=tail,
        impulse_d=mon.imp_d,impulse_l=mon.imp_l,
        hash=fingerprint(arrays))
    if dest:
        dest=Path(dest);dest.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dest,**arrays,scenario=json.dumps(case,default=serial),result=json.dumps(result,default=serial),policy=family,
            policy_ms=timings,loop_ms=cycles)
    return result
def brief(r):
    print(r['seed'],r['family'],r['group'],r['steps'],'dock',np.round(r['err'],3),'events',[r[k] for k in ('door_contact','door_open','lever_contact','power_on','end_sec')],
        'angles',np.round([r[k] for k in ('door_max_rad','lever_max_rad','lever_final_rad')],3),'force',np.round([r['door_peak_N'],r['lever_peak_N']],2),
        'end',np.round([r['tilt_end_deg'],r['end_speed_max'],r['end_double_support']],3),'stable',r['stable'],'clear',r['cleared'],'fall',r['fall'],'PASS',r['success'],flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=2015010);p.add_argument('--fixed',action='store_true')
    p.add_argument('--policy',default='transfer');p.add_argument('--speed',type=float,default=.345)
    p.add_argument('--nominal',action='store_true')
    a=p.parse_args();s=scenario(a.seed)
    if a.fixed or a.nominal:s.update(dist=0. if a.fixed else 2.16,side=0.,resistance=1.,mu=.6,jitter=not a.fixed)
    r=episode(s,a.policy,a.speed,dest=RUN/'dev'/f"{a.seed}_{a.policy}{'_fixed' if a.fixed else ''}.npz")
    brief(r);put(RUN/'dev/last.json',r)
