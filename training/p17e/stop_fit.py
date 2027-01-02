"""Optimize braking feedback on 4 local MuJoCo workers using paired common random starts."""
import os,sys,json,time,copy,math,argparse,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'p17'),str(HERE.parent/'p16'),str(HERE.parent)]
from lab import case,DT,environment,plan,params,rollout,mj,angle
from scores import stats
from stopper import Controller,START,SCALE,HOME
SH=mj.mjtState.mjSTATE_INTEGRATION
def library(seed,count):
    rng=np.random.default_rng(seed)
    out=[]
    for j in range(count):
        v=rng.uniform(.154,.26)
        w=[0.,0.,.26,-.26][j%4]
        if w:w=math.copysign(float(rng.uniform(.17,.31)),w)
        b=int(rng.integers(144,252))
        tilt=rng.uniform(-180.,180.)
        if j%5 in [0,2]:tilt=math.degrees(w*.02*(b-25))+rng.uniform(-35.,35.)
        at=int(rng.integers(-7,10))
        if j%5==3:at=-int(rng.integers(29,90))
        hits=[] if j%5==4 else [(b+at,rng.uniform(3.2,8.15),tilt)]
        s=case(seed+j,v,w,hits,b+94,25,94,mu=rng.uniform(.405,.812))
        s['brake']=True
        out.append(s)
    return out
def view(e):
    from types import SimpleNamespace
    q,u=e.data.qpos.view(),e.data.qvel.view()
    q.flags.writeable=u.flags.writeable=False
    return SimpleNamespace(data=SimpleNamespace(qpos=q,qvel=u),dt=DT)
def init(s):
    e=environment('flat');m,d=e.model,e.data
    m.geom_friction[e._feet,0]=s['mu']
    e.reset(s['seed'],False)
    if 'trim_base' in s:
        import importlib,stoptrim
        g=importlib.import_module(s['trim_base']).Controller(np.array(s['trim_params']))
        ctrl=stoptrim.Controller(stoptrim.START,base=g)
    else:
        ctrl=Controller(START)
    frame=view(e)
    cmd,force=plan(s)
    for i in range(1,s['b']+1):
        act=ctrl.act(frame,*cmd[i-1])
        d.ctrl[:]=np.clip(e.stand+np.clip(act,-1.5,1.5),e._lo,e._hi)
        d.xfrc_applied[e._torso,:2]=force[i]
        mj.mj_step(m,d,nstep=10)
        mj.mj_fwdPosition(m,d)
        if d.qpos[2]<.58 or 1-2*sum(d.qpos[4:6]**2)<math.cos(.78):return None
    snap=np.empty(mj.mj_stateSize(m,SH))
    mj.mj_getState(m,d,snap,SH)
    return s,ctrl,snap,force[s['b']+1:]
def evaluate(job):
    p,pack=job
    s,c,snap,force=pack
    ctrl=copy.deepcopy(c)
    if p is None:ctrl=ctrl.base
    elif 'trim_base' in s:ctrl.trim=p
    else:ctrl.p=p
    e=environment('flat');m,d=e.model,e.data
    m.geom_friction[e._feet,0]=s['mu']
    mj.mj_resetData(m,d)
    mj.mj_setState(m,d,snap,SH)
    frame=view(e);q=d.qpos;u=d.qvel
    trace=np.empty((len(force),8))
    last=d.ctrl.copy()
    for i,f in enumerate(force):
        act=ctrl.act(frame,0.,0.)
        d.ctrl[:]=np.clip(e.stand+np.clip(act,-1.5,1.5),e._lo,e._hi)
        d.xfrc_applied[e._torso,:2]=f
        mj.mj_step(m,d,nstep=10)
        mj.mj_fwdPosition(m,d)
        tilt=math.acos(max(-1.,min(1.,1.-2.*(q[4]*q[4]+q[5]*q[5]))))
        if q[2]<.58 or tilt>.78:return (-2.+i/95,0,0,0,0.,0.,0.,0.,i+1)
        contact=True
        if i>=len(force)-11:
            hit=d.contact.geom
            flags=np.zeros(m.ngeom,dtype=bool)
            flags[hit[hit[:,0]==0,1]]=True;flags[hit[hit[:,1]==0,0]]=True
            contact=flags[e._feet].any(1).all()
        trace[i]=math.hypot(q[0]-c.rx,q[1]-c.ry),abs(math.atan2(math.sin(angle(q)-c.theta),math.cos(angle(q)-c.theta))),tilt,math.hypot(*u[:2]),math.hypot(*u[3:6]),contact,float(np.sum((d.ctrl-last)**2)),q[2]
        last[:]=d.ctrl
    tail=trace[-11:]
    ok=bool(tail[:,5].all() and tail[:,2].max()<=math.radians(5) and tail[:,4].max()<=.5 and tail[:,3].mean()<=.08)
    err,yaw=trace[-1,:2];precise=ok and err<=.05 and yaw<=.15
    speed=tail[:,3].mean()
    smooth=trace[:,6].mean()
    score=2.+2.5*ok+1.1*precise+3.8*math.exp(-err/.044)+1.3*math.exp(-yaw/.082)
    score+=1.3*math.exp(-speed/.034-tail[:,4].mean()/.22-tail[:,2].mean()/.08)
    score+=.6*math.exp(-trace[38:,3].mean()/.07)-min(.8,7*smooth)-min(1.,3*trace[:,2].max())
    return (float(score),1,int(ok),int(precise),float(err),float(yaw),float(speed),float(smooth),len(trace))
def summary(x):
    x=np.array(x)
    return dict(avg=float(x[:,0].mean()),alive=int(x[:,1].sum()),stop=int(x[:,2].sum()),precise=int(x[:,3].sum()),err=float(np.median(x[x[:,1]>0,4])) if x[:,1].any() else None,n=len(x),steps=int(x[:,8].sum()))
def run(args):
    dest=HOME/args.name;dest.mkdir(parents=True,exist_ok=False)
    lam=args.pop;n=len(START);mu=lam//2
    rng=np.random.default_rng(args.seed)
    train=library(1201010,args.count);dev=library(1205010,args.dev)
    (dest/'config.json').write_text(json.dumps(dict(args=vars(args),train=train,dev=dev,sha256=hashlib.sha256((HERE/'stopper.py').read_bytes()).hexdigest()),indent=1))
    centre=START.copy() if not args.start else np.load(HOME/args.start/'best.npy')
    scale=SCALE
    weights=np.log(mu+.5)-np.log(1+np.arange(mu));weights/=weights.sum()
    eff=1/(weights@weights)
    cs=(eff+2.)/(n+eff+5);cc=(4+eff/n)/(n+4+2*eff/n);c1=2/((n+1.3)**2+eff)
    cm=min(1-c1,2*(eff-2+1/eff)/((n+2)**2+eff));damp=1+cs+2*max(0,math.sqrt((eff-1)/(n+1))-1)
    chi=math.sqrt(n)*(1-1/(4*n)+1/(21*n*n));mean=np.zeros(n);C=np.eye(n);pc=np.zeros(n);ps=np.zeros(n);sigma=args.sigma
    steps=valid_steps=0
    with ProcessPoolExecutor(max_workers=4) as pool:
        def sim(pop,sets):
            return np.array(list(pool.map(evaluate,[(p,b) for p in pop for b in sets]))).reshape(len(pop),len(sets),-1)
        packed=list(pool.map(init,train+dev))
        trainset=[p for p in packed[:len(train)] if p is not None]
        val=[p for p in packed[len(train):] if p is not None]
        print('Eligible starts:',len(trainset),len(val),flush=True)
        base,pre=sim([None,centre],val)
        valid_steps+=int(base[:,8].sum()+pre[:,8].sum())
        print('P17',summary(base),'init',summary(pre),flush=True)
        (dest/'pilot.json').write_text(json.dumps(dict(original=summary(base),initial=summary(pre),eligible=[p[0]['seed'] for p in trainset+val])))
        best=centre.copy();value=pre[:,0].mean()
        np.save(dest/'best.npy',best)
        for it in range(1,args.generations+1):
            group=[trainset[i] for i in rng.choice(len(trainset),size=args.batch,replace=False)]
            eig,Q=np.linalg.eigh(C);sd=np.sqrt(np.maximum(eig,1e-12))
            z=rng.normal(size=(lam//2,n));z=np.vstack([z,-z])
            moves=z@(Q*sd).T
            pop=centre+(mean+sigma*moves)*scale
            results=sim(pop,group)
            scores=results[:,:,0].mean(1)
            steps+=int(results[:,:,8].sum())
            idx=np.argsort(-scores);y=moves[idx[:mu]]
            direction=weights@y
            mean+=sigma*direction
            ps=(1-cs)*ps+math.sqrt(cs*(2-cs)*eff)*(Q@((Q.T@direction)/sd))
            rise=np.linalg.norm(ps)/math.sqrt(1-(1-cs)**(2*it))/chi<1.4+2/(n+1)
            pc=(1-cc)*pc+int(rise)*math.sqrt(cc*(2-cc)*eff)*direction
            C=(1-c1-cm+c1*(not rise)*cc*(2-cc))*C+c1*np.outer(pc,pc)+cm*((y.T*weights)@y)
            sigma=float(np.clip(sigma*math.exp(cs/damp*(np.linalg.norm(ps)/chi-1)),.055,1.42))
            avg=centre+mean*scale
            report={}
            if it==1 or it%args.interval==0 or it==args.generations:
                opts=np.stack([avg,pop[idx[0]]])
                evals=sim(opts,val)
                valid_steps+=int(evals[:,:,8].sum())
                report['dev']=[summary(row) for row in evals]
                ei=evals[:,:,0].mean(1).argmax();ev=report['dev'][ei]
                if ev['avg']>value:
                    value=ev['avg'];best=opts[ei].copy()
                    np.save(dest/'best.npy',best)
                print('dev',ev)
            record=dict(iteration=it,steps=steps,valid_steps=valid_steps,avg=float(scores.mean()),best_dev=float(value),sigma=sigma,**report)
            with (dest/'progress.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            np.savez(dest/'state.npz',iteration=it,steps=steps,valid_steps=valid_steps,mean=mean,C=C,pc=pc,ps=ps,sigma=sigma,centre=centre,scale=scale,best=best,value=value,rng=json.dumps(rng.bit_generator.state))
            print(it,steps,round(scores.mean(),3),round(value,3),round(sigma,3),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('name')
    a.add_argument('--generations',type=int,default=26)
    a.add_argument('--count',type=int,default=110)
    a.add_argument('--dev',type=int,default=26)
    a.add_argument('--interval',type=int,default=5)
    a.add_argument('--batch',type=int,default=4)
    a.add_argument('--pop',type=int,default=14)
    a.add_argument('--seed',type=int,default=1200088)
    a.add_argument('--sigma',type=float,default=.7)
    a.add_argument('--start',default='')
    run(a.parse_args())
