"""P1.8 replay and metrics. Original clock, dynamics, contact tests and goal integrator."""
from space18 import *
from types import SimpleNamespace
from actor18 import Controller,skills,ease

def schedule(spec):
    x=np.zeros(spec['n']+1,dtype=np.int32)
    for a,b,k in spec.get('cues',[]):
        assert 0<=a<b<=len(x) and 0<=k<len(CUES)
        x[a:b]=k
    return x

def demonstration(cues):
    # A fixed comparison target shared by all policies. Causal 0.44 s transitions,
    # then a common 80 ms tracking allowance, no parameter from the trained controller.
    table=skills()['reference']
    ends=np.r_[0,np.flatnonzero(np.diff(cues))+1,len(cues)]
    y=np.zeros((len(cues),17))
    for a,b in zip(ends,ends[1:]):
        span=np.arange(b-a);v=np.minimum(1.,(span+1)/22.)[:,None]
        h=v**3*(10.+v*(-15.+6.*v))
        y[a:b]=y[a-1]+h*(table[cues[a],np.minimum(span,100)]-y[a-1])
    return np.pad(y,((5,0),(0,0)),mode='edge')[:len(cues)]
def skeleton(r):
    # The lower body is an illustrative, phase-aligned retarget of the human walk.
    # The common 17-DOF upper reference is the only quantity used in pose scores.
    k=len(r.t)
    cyc=skills()['gait'][(r.phase*512/(2*np.pi)).astype(int)%512].copy()
    moving=np.any(r.cmd[:k]!=0,axis=1).astype(float)
    envelope=np.convolve(np.pad(moving,(16,0)),np.ones(17)/17.,'valid')
    mask=np.convolve(np.pad((r.cues[:k]!=0).astype(float),(24,0)),np.ones(25)/25.,'valid')
    tgt=STAND+envelope[:,None]*cyc
    tgt[:,12:]+=r.human-(mask*envelope)[:,None]*cyc[:,12:]
    for leg in (0,6):
        tgt[:,leg]-=.12
        tgt[:,leg+3]+=.25
        tgt[:,leg+4]-=.13
    return tgt
def rollout(spec,mod,p=None,path=None):
    n=spec['n'];g=spec['g'];kind=spec['terrain']
    e=environment(kind);d=e.data;m=e.model
    e.gravity=g;m.opt.gravity[:]=(0.,0.,-g)
    # The priority-1 sole spheres take precedence over the priority-0 flooring.
    m.geom_friction[e._feet,0]=spec['mu']
    e.reset(spec['seed'],False)
    cmd,force=plan(spec)
    cues=schedule(spec);ctrl=Controller(p,mod);phase=np.zeros(n+1);phase[0]=ctrl.phase
    q=d.qpos;u=d.qvel
    # Only physical state is exposed to the feedback controller.
    view=SimpleNamespace(data=SimpleNamespace(qpos=q.view(),qvel=u.view()),dt=DT)
    view.data.qpos.flags.writeable=False;view.data.qvel.flags.writeable=False
    t=np.empty((n+1,12));feet=np.empty((n+1,2,3));down=np.empty((n+1,2),bool);low=np.empty((n+1,2))
    qpos=np.empty((n+1,36));qvel=np.empty((n+1,35));target=np.empty((n+1,29))
    if path:
        offsets=[0];pairs=[];where=[];depth=[];motor=np.empty((n+1,29))
        cpfr=[]
    touch=np.zeros(m.ngeom,dtype=bool)
    floor_count=getattr(e,'floor_count',1)
    walls=getattr(e,'wall_ids',[])
    lookup=np.zeros(m.ngeom,dtype=np.int8);lookup[e._feet]=1
    fell=False;wall=False;bad=False
    boxhit=set()
    for i in range(n+1):
        if i:
            action=ctrl.act(view,cmd[i-1,0],cmd[i-1,1],int(cues[i-1]))
            phase[i]=ctrl.phase
            d.ctrl[:]=np.clip(e.stand+np.clip(action,-1.5,1.5),e._lo,e._hi)
            d.xfrc_applied[e._torso,:2]=force[i]
            mj.mj_step(m,d,nstep=10)
            mj.mj_fwdPosition(m,d)
        a,b,c,r=q[3:7]
        tilt=math.acos(max(-1.,min(1.,1.-2.*(b*b+c*c))))
        yaw=math.atan2(2.*(a*r+b*c),1.-2.*(c*c+r*r))
        f=d.geom_xpos[e._feet]
        feet[i]=f.mean(axis=1);feet[i,:,2]-=.005
        low[i]=f[:,:,2].min(axis=1)-.005
        contacts=d.contact.geom
        touch.fill(False)
        left=contacts[:,0];right=contacts[:,1]
        ci=left<floor_count;cj=right<floor_count
        touch[right[ci]]=True;touch[left[cj]]=True
        ct=touch[e._feet]
        down[i]=ct.any(axis=1)
        if kind!='flat':
            envg=np.r_[left[ci],right[cj]]
            boxhit.update(envg.tolist())
            if walls and any(z in walls for z in envg):wall=True
            if np.any(lookup[right[ci]]==0) or np.any(lookup[left[cj]]==0):bad=True
        slip=0.
        if i:
            pair=prev&ct
            delta=f[:,:,:2]-lastxy
            slip=.5*float(((np.sqrt((delta*delta).sum(2))*pair).sum(1)/np.maximum(1,pair.sum(1))).sum())
        prev=ct;lastxy=f[:,:,:2]
        t[i]=(q[0],q[1],q[2],yaw,tilt,u[0],u[1],u[5],math.hypot(*u[3:6]),slip,math.hypot(*u[:2]),float(wall))
        qpos[i]=q;qvel[i]=u;target[i]=d.ctrl
        if path:
            motor[i]=d.actuator_force
            offsets.append(offsets[-1]+len(contacts))
            pairs.append(contacts.copy());where.append(d.contact.pos.copy());depth.append(d.contact.dist.copy())
            cpfr.append(d.contact.friction[:,0].copy())
        if q[2]<.58 or tilt>.78:
            fell=True;break
    k=i+1
    if not np.isfinite(t[:k]).all() or d.warning.number.any() or not np.isfinite(q).all():raise FloatingPointError(spec)
    t=t[:k];t[:,3]=np.unwrap(t[:,3]);ct=down[:k]
    ref=reference(qpos[0],cmd)
    r=SimpleNamespace(t=t,ct=ct,ft=feet[:k],low=low[:k],fall=fell,wall=wall,bad=bad,hit=boxhit,q=qpos[:k],u=qvel[:k],ctrl=target[:k],cmd=cmd,ref=ref,force=force,n=i,s=spec,cues=cues[:k],phase=phase[:k],human=demonstration(cues[:k]))
    if path:
        np.savez_compressed(path,phase=r.phase,cue=r.cues,mimic_target=skeleton(r),upper_reference=r.human+STAND[12:],reference=ref,qpos=qpos[:k],qvel=qvel[:k],ctrl=target[:k],actuator_force=motor[:k],time=np.arange(k)*DT,
            cmd=cmd[:k],push=force[:k],contact=ct,feet=feet[:k],low=low[:k],track=t,
            contact_geom=np.concatenate(pairs),contact_pos=np.concatenate(where),contact_dist=np.concatenate(depth),
            contact_mu=np.concatenate(cpfr),contact_offsets=np.array(offsets),scenario=encode(spec),policy=mod,
            terminated=fell,truncated=not fell,reason='fall' if fell else 'timeout',wall=wall,body_impact=bad,
            surfaces=np.array(sorted(boxhit),int))
    return r
