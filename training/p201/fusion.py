"""FIRST LIGHT P2.0.1. Physics loop adapted from p20/session.py. No changes to earlier modules."""
import sys
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'p20'))
from learn import *
from p20.arm.servo import Arm,slow,spline
from p115 import advance
from measures201 import metrics
OUT=P/'run'
INIT=np.array([0.,0.,0.,.235,.005,.62,.52,.105,.09,1.43,.34,.08,1.08])
class Sight:
    """Analytic head pinhole with an identified marker. No RGB recognition."""
    def __init__(self,m):
        self.m=m;self.cam=m.body('torso_link').id;self.pad=m.geom('cab_door_pad').id
        self.hit=np.empty(1,np.int32)
    def observe(self,d):
        R=d.xmat[self.cam].reshape(3,3)
        eye=d.xpos[self.cam]+R@np.array([.114,0,.416])
        v=d.geom_xpos[self.pad]-eye
        x,y,z=v@R
        az=math.atan2(y,x);el=math.atan2(-z,math.hypot(x,y))
        valid=abs(az)<.84 and abs(el)<1.13
        if valid:
            mj.mj_ray(self.m,d,eye,v/np.linalg.norm(v),None,1,self.cam,self.hit)
            valid=self.hit[0]==self.pad
        return bool(valid),az,el
class Early(Arm):
    def seed(self,ready,seconds):
        self.seconds=seconds
        R=self.kin.hand(self.d)[1]
        self.start[3]=math.atan2(R[2,0],R[0,0])
        self.pose=self.start-self.origin
        self.elapsed=.38
        self.prepared=self.q.copy();self.ik=self.q.copy()
    def act(self,u):
        if self.phase!='lift':return super().act(u)
        goal=self.trajectory()
        end=self.kin.solve(self.d.qpos,self.ik,goal[:3],goal[3],5)
        self.ik=end
        s=slow(self.age/self.seconds)
        desired=self.prepared+s*(end-self.prepared)
        step=np.clip(desired-self.q,-.047,.047)
        self.q+=step
        u[22:29]=self.q+.48*self.damp*step/.020+self.d.qfrc_bias[28:35]/self.kp*.8
        u[15]+=.074+.019*s;u[18]-=.114+.064*s
        return u
    def trajectory(self):
        if self.phase!='lift':
            # The original recovery endpoint corresponds to a relaxed arm.
            self.start=self.origin+np.array([-.257,-.038,.545,-1.452])
            return super().trajectory()
        dx,dz,lx,lz,dy,beta=self.params
        a=self.age/self.seconds
        self.goal=np.array([-.039,dy-.03,1.06+dz,.596])
        if a>=1:self.move('door')
        self.age+=.02;self.elapsed+=.02
        return self.origin+self.goal
def episode(case,z,variant='full',speed=.385,params=None,dest=None,limit=12.,dry=False,tail=74):
    family='P2.0.1_'+variant
    params=frozen()
    m,d,mon,feet,x,y=load_world(case)
    mode=case['mode']
    g=advance.final().copy();g[17]+=z[0];g[16]+=z[1];g[22]+=z[2]
    ctrl=advance.Controller(g)
    look=Sight(m);signals=[];bias=np.zeros(3);wrist0=None
    st=view(d);q=d.qpos;u=d.qvel;stand=m.key_ctrl[m.key('stand').id]
    lower,upper=m.actuator_ctrlrange.T
    dist=case['dist'];side=case['side']
    plan=Approach((dist,side),speed,brake=z[3],lead=z[4])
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
    wait=int(round(z[5]/DT))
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
        # Predicted time remaining under the current distance-dependent braking profile.
        r=max(0.,dist-plan.distance-plan.lead)
        eta=(plan.stop-i)*DT if plan.stop>=0 else max(0.,r-plan.brake)/speed+math.log(1.+min(r/plan.brake,1.)*(speed-.139)/.139)*plan.brake/(speed-.139)
        visible,az,el=look.observe(d)
        attending=slow((plan.distance-.12)/.7)*(1.-slow((-eta-.05)/1.55))
        tracking=attending if variant!='blind' else 0.
        if visible:
            target=np.array([np.clip((az+q[19])*z[6],-.21,.21),np.clip(el+q[21],0,.42)*z[7]])
            bias[:2]+=.10*(target-bias[:2])
        else:bias[:2]*=.94
        base_target[12]+=tracking*bias[0]
        base_target[14]+=tracking*bias[1]
        # Shift load toward the supporting leg, tracking the measured support centroid.
        centroid=d.geom_xpos[feet].mean(axis=1)
        support=ctlog[-1].any(axis=1)
        lateral=(np.average(centroid[:,1],weights=1.+5*support)-com[-1][1])
        bias[2]+=.19*(np.clip(lateral,-.09,.09)-bias[2])
        base_target[13]-=z[8]*bias[2]*min(1.,v/.18)
        lift=slow((z[9]-eta)/(z[9]+z[5]+.14)) if mode!='idle' else 0.
        signals.append([visible,az,el,tracking*bias[0],tracking*bias[1],bias[2],lift,eta])
        ready=np.array([z[10],-.212,-.06,z[11],.19,-.16,.17])
        if arm is None and lift>0:
            phase='prepare'
            base_target[22:29]+=lift*(ready-base_target[22:29])
            base_target[15]+=.074*lift;base_target[18]-=.114*lift
        if plan.stop>=0 and i>=plan.stop+wait:
            if begin is None:
                err=np.array([q[0]-dist,q[1]-side,yaw(q)])
                dockerr=float(np.linalg.norm(err[:2]))
                docked=bool(dockerr<.060 and abs(err[2])<.18 and tilt(q)<.15 and np.linalg.norm(u[:2])<.10)
                if docked or i>=plan.stop+80:
                    begin=i
                    p=params.predict(err)
                    if not dry and docked and mode!='idle':
                        arm=Early(m,d,mon,x-(.155 if mode=='near' else 0.),y,p.copy())
                        arm.seed(ready,z[12])
            if begin is not None:
                if dry or mode=='idle' or not docked:
                    phase='declined'
                    if end is None:end=i
                    if not docked:
                        base_target[22:29]+=slow((i-end)/50)*(stand[22:29]-base_target[22:29])
                else:
                    if mode=='abort' and first_o is not None:arm.abort=True
                    arm.params[:]=params.adapt(p,arm.phase,mon)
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
                    cf=np.zeros(6);mj.mj_contactForce(m,d,k,cf)
                    surface.append([10*i+j+1,obj,link,*d.contact.pos[k],d.contact.dist[k],*cf[:3]])
                    penetration.append(d.contact.dist[k])
                    if link not in hands:other.append(cf[0])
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
    arrays=dict(signals=np.array(signals),weights=z,qpos=a,qvel=vel,ctrl=np.array(commands),nominal=np.array(actors),actuator_force=np.array(motors),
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
    result.update(metrics(arrays,result))
    if dest:
        dest=Path(dest);dest.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dest,**arrays,scenario=json.dumps(case,default=serial),result=json.dumps(result,default=serial),policy=family,
            policy_ms=timings,loop_ms=cycles)
    return result
def brief(r):
    print(r['seed'],r['family'],r['group'],r['steps'],'dock',np.round(r['err'],3),'events',[r[k] for k in ('door_contact','door_open','lever_contact','power_on','end_sec')],
        'angles',np.round([r[k] for k in ('door_max_rad','lever_max_rad','lever_final_rad')],3),'force',np.round([r['door_peak_N'],r['lever_peak_N']],2),
        'end',np.round([r['tilt_end_deg'],r['end_speed_max'],r['end_double_support']],3),'stable',r['stable'],'clear',r['cleared'],'fall',r['fall'],'PASS',r['success'],flush=True)
