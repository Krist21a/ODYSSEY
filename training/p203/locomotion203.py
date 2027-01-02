"""Dynamic lengthening and terminal sagittal stance in the FIRST LIGHT closed loop."""
from common203 import *
from p203.reach.transition import ContinuousEarly
def run203(case,pars,reach=None,**kw):
    if reach is None and len(pars)>10:reach=dict(pitch=pars[10],yaw=pars[11],ankle=pars[12])
    p=np.load(Q/'selected.npz')['params'].copy()
    z=selected();z[9]+=.16+p[1];z[11]+=p[12];z[4]+=pars[5]
    v=Profile(case,pars,z).cruise
    return loop203(case,z,p,pars,reach,speed=v,**kw)
class PhaseClock:
    """Bounded period feedback. No phase reset or joint-state intervention."""
    def act(self,e,v,w):
        dr=self.driver;g=dr.pace
        if not self.start and abs(v)+abs(w)<.001:return super().act(e,v,w)
        self.n203+=1
        tau=self.n203*.02
        duration=self.total-.5
        window=slow(tau/.40)*(1.-slow((tau-duration+.06)/.23))
        goal=(self.cycles+.379)
        # Shorter initial transfer, slightly longer braking step.
        target=goal*(tau-.02)/duration+.068*math.sin(math.pi*min(1.,tau/duration))
        target+=self.arc*math.sin(2*math.pi*min(1.,tau/duration))
        error=np.clip(self.phase/np.pi+.379-target,-.32,.32)
        T=np.clip(duration/goal-.012*math.cos(math.pi*min(1.,tau/duration))+self.strength*error,.365,.568)
        old=dr.p[:4].copy()
        risk=max(dr.guard.gate,g.stress)
        a=window*max(0.,1.-max(0.,risk-.52)*1.95)
        dr.p[:4]+=a*(np.array([T,0.,0.,.06])-dr.p[:4])
        try:return super().act(e,v,w)
        finally:dr.p[:4]=old
def phasecontrol(ctrl,p):
    b=ctrl.pace.base
    class Clock(PhaseClock,type(b)):pass
    b.__class__=Clock;b.n203=0;b.total=p[0];b.cycles=p[8];b.strength=p[9];b.arc=p[13]
class Profile(Approach):
    def __init__(self,c,p,z):
        super().__init__((c['dist'],c['side']),.4,lead=z[4])
        self.N=int(round(p[0]*50))
        ts=np.arange(25,self.N)*DT;eta=self.N*DT-ts
        mix=np.array([slow((t-.83)/.75)*slow((s-1.08)/.68) for t,s in zip(ts,eta)])
        edge=np.where(ts<2.,p[6],.139+(.362-.139)*np.minimum(1.,eta/1.03)**1.6)
        rest=edge*(1-mix)
        self.cruise=((c['dist']-self.lead)/DT-rest.sum())/mix.sum()
        self.cmd=rest+self.cruise*mix
    def command(self,q):
        i=self.clock;self.clock+=1
        if i<25:return 0.,0.
        if i>=self.N:self.stop=self.N;return 0.,0.
        v=float(self.cmd[i-25]);a=self.distance/self.x
        path=6.*self.y*a*(1-a)/self.x
        w=np.clip(4.*(path-self.angle),-.15,.15)
        self.distance+=DT*v*math.cos(self.angle+.5*DT*w)
        self.angle+=w*DT
        return v,w
class Landing(Hold):
    gain=1.10
    def finish(self,d,u,eta,support,com,p):
        tgt=super().act(d,u,eta,support,com)
        if eta>p[4]:return tgt
        h=slow((p[4]-eta)/.255)
        if not hasattr(self,'side'):
            span=d.geom_xpos[self.feet].mean(1)
            self.side=1 if span[1,0]>span[0,0] else -1
        shift=h*p[3]*self.side
        v=d.qvel[0];brake=p[7]*v*slow((p[4]-eta)/.15)*(1.-slow((-eta-.36)/.38))
        for b,sign in [(0,1.),(6,-1.)]:
            tgt[b]-=sign*shift
            tgt[b+4]+=sign*shift+brake
        return tgt
def enrich3(a,r):
    enrich(a,r)
    t=a['time'];stop=r['approach_done'] or t[-1]
    q=a['qpos'];f=a['feet'].mean(2)[:,:,0]
    k=min(len(q)-1,round((r['operation_start'] or t[-1])/.02))
    r['stagger']=100*(f[k,0]-f[k,1])
    s=(t>stop-.10)&(t<stop+1.10)
    x=a['com'][s,0];r['reversal']=100*(max(x)-x[-1])
    r['back_cm']=100*(max(q[s,0])-q[s,0][-1])
    r['endgap']=100*(f[-1,0]-f[-1,1])
    seg=(t>1.)&(t<stop-.75)
    r['cruise']=(q[seg,0][-1]-q[seg,0][0])/np.ptp(t[seg]) if seg.sum()>1 else 0.
    r['waist']=float(np.degrees(np.max(q[k:,21])))
    take=(t>1.5)&(t<stop-1.20)
    steps=[dx*100 for time,dx,side in r['steps_log'] if 1.5<time<stop-1.20]
    r['steady_cm']=np.median(steps) if steps else 0.
    r['front']=float(100*(np.max(a['com'][k:,0])-a['com'][-25:,0].mean()))
    r['rebound']=float(np.ptp(a['com'][s,1])*100)
    pos=a['com'][:,0]
    idx=t>stop+.12
    if idx.any() and r['operation_start']:
        sel=(t>stop+.12)&(t<stop+1.18)
        r['residual_cm']=100*(np.max(pos[sel])-pos[sel][-1]) if sel.any() else 10.
    else:r['residual_cm']=10.
    r['closure']=float(np.degrees(q[-1,21]))
def loop203(case,z,theta,pars,reach,variant='full',speed=.385,params=None,dest=None,limit=12.,dry=False,tail=74):
    family='P2.0.3_'+variant
    params=frozen()
    m,d,mon,feet,x,y=load_world(case)
    mode=case['mode']
    g=advance.final().copy();g[17]+=z[0];g[16]+=z[1];g[22]+=z[2]
    g[15]=pars[1];g[16]=pars[2]
    ctrl=advance.Controller(g)
    phasecontrol(ctrl,pars)
    finish=Landing(theta,feet,distxy=np.array([case["dist"],case["side"]]))
    agent=None
    if reach is not None:
        from p203.reach.control import Reach
        agent=Reach(m,d,feet,reach)
    look=Sight(m);signals=[];bias=np.zeros(3);wrist0=None
    st=view(d);q=d.qpos;u=d.qvel;stand=m.key_ctrl[m.key('stand').id]
    lower,upper=m.actuator_ctrlrange.T
    dist=case['dist'];side=case['side']
    plan=Profile(case,pars,z)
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
        eta=(plan.N-i)*DT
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
                        arm=ContinuousEarly(m,d,mon,x-(.155 if mode=='near' else 0.),y,p.copy())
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
        ac=finish.finish(d,ac,eta,support,com[-1],pars)
        if agent is not None:ac=agent.act(d,ac,phase,eta,mon,com[-1])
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
    arrays=dict(new_params=pars,theta=theta,signals=np.array(signals),weights=z,qpos=a,qvel=vel,ctrl=np.array(commands),nominal=np.array(actors),actuator_force=np.array(motors),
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
    enrich3(arrays,result)
    if dest:
        dest=Path(dest);dest.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dest,**arrays,scenario=json.dumps(case,default=serial),result=json.dumps(result,default=serial),policy=family,
            policy_ms=timings,loop_ms=cycles)
    return result
