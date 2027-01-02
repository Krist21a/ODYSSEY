"""P1.7 physics. Event plans are privately owned by the simulator, never by a controller."""
import math, json, os, sys, time, hashlib, importlib
from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'p16'
RUN=HERE/'run'
OUT=RUN/'eval'
sys.path[:0]=[str(HERE),str(BASE),str(HERE.parent)]
from g1_env import G1Env,ASSET
import move
DT=.02
def encode(v):return json.dumps(v,ensure_ascii=False,allow_nan=False,sort_keys=True,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())
def case(seed,v=.2,w=0.,pulses=(),n=245,start=25,stop=53,g=9.81,mu=.6,terrain='flat'):
    return dict(seed=int(seed),v=float(v),w=float(w),n=int(n),a=int(start),b=int(n-stop),g=float(g),mu=float(mu),
                pulses=[[int(a),float(amp),float(deg)] for a,amp,deg in pulses],terrain=terrain)
@lru_cache(maxsize=6)
def environment(kind):
    if kind=='flat':return G1Env(horizon=600)
    from field import Ground
    return Ground(kind)
@lru_cache(maxsize=16)
def params(name):
    if name is None:return None
    return np.load(RUN/name/'best.npy') if name!='p16' else np.load(BASE/'run/turn/best.npy')

def policy(name,p):
    if name=='p16':return move.Controller(params(name))
    return importlib.import_module(name).Controller(p)

def angle(q):
    a,b,c,d=q[3:7]
    return math.atan2(2*(a*d+b*c),1.-2.*(c*c+d*d))
def plan(spec):
    n=spec['n'];cmd=np.zeros((n+1,2));cmd[spec['a']:spec['b']]=[spec['v'],spec['w']]
    force=np.zeros((n+1,2))
    for t,amp,deg in spec['pulses']:
        assert 0<=t and t+5<=n
        rad=math.radians(deg)
        force[t+1:t+6]+=np.array([math.cos(rad),math.sin(rad)])*amp/.10
    return cmd,force

def rollout(spec,mod,p=None,path=None):
    n=spec['n'];g=spec['g'];kind=spec['terrain']
    e=environment(kind);d=e.data;m=e.model
    e.gravity=g;m.opt.gravity[:]=(0.,0.,-g)
    # The priority-1 sole spheres take precedence over the priority-0 flooring.
    m.geom_friction[e._feet,0]=spec['mu']
    e.reset(spec['seed'],False)
    cmd,force=plan(spec)
    ctrl=policy(mod,p)
    q=d.qpos;u=d.qvel
    # Only physical state is exposed to the feedback controller.
    view=SimpleNamespace(data=SimpleNamespace(qpos=q.view(),qvel=u.view()),dt=DT)
    view.data.qpos.flags.writeable=False;view.data.qvel.flags.writeable=False
    t=np.empty((n+1,12));feet=np.empty((n+1,2,3));down=np.empty((n+1,2),bool);low=np.empty((n+1,2))
    if path:
        qpos=np.empty((n+1,36));qvel=np.empty((n+1,35));target=np.empty((n+1,29))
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
            action=ctrl.act(view,cmd[i-1,0],cmd[i-1,1])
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
        if path:
            qpos[i]=q;qvel[i]=u;target[i]=d.ctrl;motor[i]=d.actuator_force
            offsets.append(offsets[-1]+len(contacts))
            pairs.append(contacts.copy());where.append(d.contact.pos.copy());depth.append(d.contact.dist.copy())
            cpfr.append(d.contact.friction[:,0].copy())
        if q[2]<.58 or tilt>.78:
            fell=True;break
    k=i+1
    if not np.isfinite(t[:k]).all() or d.warning.number.any() or not np.isfinite(q).all():raise FloatingPointError(spec)
    t=t[:k];t[:,3]=np.unwrap(t[:,3]);ct=down[:k]
    if path:
        np.savez_compressed(path,qpos=qpos[:k],qvel=qvel[:k],ctrl=target[:k],actuator_force=motor[:k],time=np.arange(k)*DT,
            cmd=cmd[:k],push=force[:k],contact=ct,feet=feet[:k],low=low[:k],track=t,
            contact_geom=np.concatenate(pairs),contact_pos=np.concatenate(where),contact_dist=np.concatenate(depth),
            contact_mu=np.concatenate(cpfr),contact_offsets=np.array(offsets),scenario=encode(spec),policy=mod,
            terminated=fell,truncated=not fell,reason='fall' if fell else 'timeout',wall=wall,body_impact=bad,
            surfaces=np.array(sorted(boxhit),int))
    return t,ct,feet[:k],low[:k],fell,wall,bad,boxhit

def features(run,s):
    t,ct,ft,low,fall,wall,bad,hit=run
    a,b=s['a'],s['b'];n=len(t)-1;v=s['v'];w=s['w']
    dt=np.maximum(0,np.minimum(b,np.arange(n+1))-a)*DT
    yaw=t[:,3]-t[0,3]
    angle=.5*(t[1:,3]+t[:-1,3])
    dxy=np.diff(t[:,:2],axis=0)
    dx=dxy[:,0]*np.cos(angle)+dxy[:,1]*np.sin(angle)
    dy=dxy[:,1]*np.cos(angle)-dxy[:,0]*np.sin(angle)
    x=np.r_[0,dx.cumsum()];y=np.r_[0,dy.cumsum()]
    z=np.column_stack((x,y,yaw))
    goal=dt[:,None]*np.array([v,0.,w])
    return z,goal

def loss_score(run,s):
    t,ct,ft,low,fall,wall,bad,hit=run
    n=len(t)-1
    z,ref=features(run,s)
    h=s['n'];a,b=s['a'],s['b'];c=max(1,h-a);end=min(n,b)
    err=z-ref;pace=t[:,4]
    horizon=(n-a)/c
    span=20
    smooth=(err[span:]-err[:-span])/(span*DT)
    quality=np.exp(-np.sum(smooth**2*[45.,60.,3.0],axis=1))
    score=3.8*horizon+1.7*(not fall)+1.65*quality[a:].sum()/c+1.65*np.exp(-80*pace[a:]**2).sum()/c
    score+=1.7*np.exp(-6*abs(err[-1,0]))+1.8*np.exp(-7*abs(err[-1,1]))+1.75*np.exp(-2.9*abs(err[-1,2]))
    score+=.95*np.exp(-3*t[-8:,10].mean()-.9*t[-8:,8].mean()-9*pace[-8:].mean())*(not fall)
    score-=min(2.,6*t[:,9].sum())+.5*min(1.,np.max(pace))
    return float(score)

if __name__=='__main__':
    for x in [(180,9),(0,7),(90,7),(90,4),(0,0)]:
        s=case(71240,.20,0.,[(78,x[1],x[0])],260,25,55)
        for pol in ['p16','reflex']:
            r=rollout(s,pol)
            print(x,pol,len(r[0])-1,r[0][-1,[0,1,3,4,10]].round(3),round(loss_score(r,s),2))
