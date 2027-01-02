"""G1: receding support target, rolling phase clock and terminal capture feedback.
The integration and cabinet monitor are the P203 loop, with instrumented planner hooks.
"""
from base205 import *
# nominal duration, clock warp, step phase, entry, lead, capture, sagittal placement,
# lateral damping, braking, stagger, terminal gate, final waist pitch, turn, terminal velocity
init5=np.array([6.09,.142,12.038,.343,.002,.075,.095,.020,.045,.061,.103,.162,.155,.014])
std5=np.array([.085,.064,.049,.019,.006,.061,.080,.027,.041,.008,.021,.010,.12,.023])
lo5=np.array([5.89,.01,11.90,.305,-.011,.012,.022,-.024,-.045,.047,.06,.14,.03,-.03])
hi5=np.array([6.27,.265,12.17,.387,.015,.25,.245,.08,.155,.077,.15,.179,.42,.07])
class Rolling(Profile):
    def __init__(self,c,p,z,k,ctrl,d,feet):
        super().__init__(c,p,z)
        self.ticks=self.N;self.k=k;self.ctrl=ctrl;self.d=d;self.feet=feet
        self.b=ctrl.pace.base;self.nominal=p[8]
        self.hdg=0.;self.lat=0.;self.filtered=0.;self.log=[];self.offset=0
        self.gap=.2;self.prev=-1;self.foot=np.zeros(2);self.landing=np.zeros(2)
        self.err=0.;self.xf=0.;self.terminal=None;self.vx=0.
    def update(self,d,contact,com,i):
        p=self.k;f=d.geom_xpos[self.feet].mean(1);support=contact.any(1)
        t=i*DT;eta=(self.N-i)*DT;phase=self.b.phase/math.pi
        self.hdg+=.075*(yaw(d.qpos)-self.hdg)
        self.lat+=.070*(com[1]-self.lat)
        self.vx+=.115*(d.qvel[0]-self.vx)
        # Divergent component and observed support. Predict braking in the support frame.
        omega=math.sqrt(9.81/max(.37,com[2]))
        self.xf=com[0]+d.qvel[0]/omega
        self.err=self.x-self.xf
        idx=int(np.argmax(np.where(support,f[:,0],-10.))) if any(support) else int(np.argmin(f[:,2]))
        sx=f[idx,0]
        remain=self.x-sx
        # Re-solve the short horizon on each control tick, compare adjacent integer
        # landing counts, reserving two staggered terminal contacts.
        target=min(.234,max(.184,self.cruise*.48))
        n=max(1,round(max(0.,remain-.22)/target))
        ranked=[]
        for a in range(max(1,n-1),n+2):
            gap=(remain-.22)/a
            score=abs(gap-target)+.011*abs(a-(eta-.89)/.466)
            ranked.append((score,a,gap))
        _,n,gap=min(ranked)
        gap=np.clip(gap,.165,.255)
        self.gap+=.16*(gap-self.gap)
        gate=slow((t-1.12)/.58)*slow((eta-.78)/.66)
        # Landing target from available space and the predicted mass over the next foot.
        aim=sx+self.gap+.14*np.clip(self.xf-sx-.115,-.05,.05)
        self.landing[1-idx]=aim
        residual=np.clip(self.gap-target,-.034,.034)
        self.filtered+=.12*(residual-self.filtered)
        self.b.cycles=self.nominal-gate*.72*self.filtered
        if i>=25 and self.ticks-i==39:
            # Re-time the endpoint from the last support and momentum, keeping the
            # arm, braking and phase clocks together. Do not reset the phase.
            offset=int(np.clip(round((self.err-.078)*43.),-2,2))
            self.offset=offset;self.N+=offset;self.b.total=self.N*DT
            if offset>0:self.cmd=np.r_[self.cmd,np.full(offset,self.cmd[-1])]
            self.terminal=[i,self.err,sx,offset,phase]
        v,w=super().command(d.qpos)
        if v>0:
            h=slow((t-1.0)/.72)*slow((eta-.36)/.72)
            dx=self.distance-d.qpos[0]-.022*min(4.,max(0.,eta-1.))
            dv=h*p[5]*np.clip(dx+self.filtered+.10*(v-self.vx),-.062,.062)
            dw=h*np.clip(p[12]*(self.angle-self.hdg)+.16*(self.y*t/(self.ticks*DT)-self.lat),-.033,.033)
            v+=dv;w+=dw
        self.log.append([i,eta,phase,sx,idx,self.xf,self.err,n,self.gap,aim,self.offset,self.filtered,v,w])
        return v,w
    def place(self,d,ac,eta,support,i):
        p=self.k;gate=slow((i-55)/28)*slow((eta-.56)/.72)
        ph=self.b.phase
        for side,j in enumerate((0,6)):
            # Swing-only sagittal IK linearization. Compensate the ankle attitude.
            h=max(0.,math.cos(ph-.34)*[1.,-1.][side])**2
            x=d.geom_xpos[self.feet[side],0].mean()
            dx=np.clip(self.landing[side]-x-.084,-.036,.042)
            goal=0. if support[side] else p[6]*gate*h*dx/.63785
            self.foot[side]+=.32*(goal-self.foot[side])
            ac[j]-=self.foot[side];ac[j+4]+=self.foot[side]
            if support[side]:
                mask=slow((.46-eta)/.44)*(1.-slow((-eta-.32)/.35))
                ac[j+5]-=mask*p[7]*np.clip(d.qvel[1],-.17,.17)
                ac[j+4]+=mask*p[13]*np.clip(d.qvel[0]-.15*self.err,-.21,.21)
        return ac
def run205(case,k=None,**kw):
    if k is None:
        with np.load(R5/'frozen.npz') as a:k=a['params']
    pars=policy().copy();dist=case['dist']
    add=max(0,2*round((dist-2.17)/.434))
    pars[[0,13,8,6,5,7,3,4,10]]=k[[0,1,2,3,4,8,9,10,11]]
    pars[0]+=add*.474+.55*np.clip(dist-2.17-add*.217,-.15,.15)
    pars[8]+=add
    pars[1]=.508
    reach=dict(pitch=pars[10],yaw=pars[11],ankle=pars[12])
    p=np.load(Q/'selected.npz')['params'].copy()
    z=selected();z[9]+=.16+p[1];z[11]+=p[12];z[4]+=pars[5]
    return loop205(case,z,p,pars,reach,k,speed=Profile(case,pars,z).cruise,**kw)
def loop205(case,z,theta,pars,reach,k5,variant='full',speed=.385,params=None,dest=None,limit=12.,dry=False,tail=74):
    family='P2.0.5_'+variant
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
    plan=Rolling(case,pars,z,k5,ctrl,d,feet)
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
        v,w=plan.update(d,ctlog[-1],com[-1],i)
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
        if eta>-.70:ac=plan.place(d,ac,eta,support,i)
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
    arrays.update(planner=np.array(plan.log),policy205=k5)
    result['retime']=plan.terminal
    mask=(arrays['time']>(result['approach_done'] or arrays['time'][-1])-.10)&(arrays['time']<(result['approach_done'] or arrays['time'][-1])+1.05)
    result['brake_sway']=float(100*np.ptp(arrays['com'][mask,1]))
    if dest:
        dest=Path(dest);dest.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dest,**arrays,scenario=json.dumps(case,default=serial),result=json.dumps(result,default=serial),policy=family,
            policy_ms=timings,loop_ms=cycles)
    return result
