"""Mirrored CMA-ES training on paired procedurally generated command sequences."""
from sim17e import *
from concurrent.futures import ProcessPoolExecutor
import argparse,importlib

def make_cases(task,rng,it,count,valid=False):
    if task!='flow':
        return importlib.import_module(task).cases(rng,it,count,valid)
    batch=[]
    for j in range(count):
        k=j if valid else (it+j*3)%10
        seed=int(rng.integers(1330000,1340000) if valid else rng.integers(1308000,1328000))
        v=float(rng.uniform(.162,.25 if it<9 else .295))
        w=float(rng.uniform(.156,.265))*(1 if k%2 else -1) if k in (1,2,4,7,8) else 0.
        t=int(rng.integers(153,191) if valid else rng.integers(101,143))
        parts=[(t,v,w)];pulses=[]
        if k in (6,7,8) and it>=3:
            pulses=[(int(rng.integers(51,90)),float(rng.uniform(3.,7.)),float(rng.uniform(-180,180)))]
        if k in (5,9) and it>=8:
            parts=[(t//2,.16,w),(t-t//2,.316,w)]
        batch.append(motion(seed,parts,pulses,float(rng.uniform(.43,.81)),25,78 if valid else 57))
    return batch

def loss(r):
    t,ref,s=r.t,r.ref,r.s
    n=len(t)-1;frac=n/s['n'];t1=min(s['b'],n)
    miss=float(np.linalg.norm(t[-1,:2]-ref[-1,:2]));yaw=abs(t[-1,3]-ref[-1,2])
    if n<48:return -5.*(1-frac),miss
    d=np.linalg.norm(t[35:,:2]-ref[35:n+1,:2],axis=1)
    tilt=np.sqrt((t[40:t1,4]**2).mean())
    spin=np.sqrt((t[40:t1,8]**2).mean())
    height=np.std(t[40:t1,2])
    slip=t[:,9].sum()
    impact=np.sqrt(np.mean(np.diff(r.u[35:t1,6:18],axis=0)**2))
    foot=r.low[35:t1].max(0)
    rhythm=np.minimum(foot/.019,1.).mean()
    quiet=t[-11:,10].mean()
    stable=not r.fall and r.ct[-10:].all() and quiet<.08 and t[-10:,4].max()<.087
    value=(4.*frac+1.2*(not r.fall)+1.2*stable+1.50*math.exp(-miss/.042)+1.45*math.exp(-miss/.119)
       +1.0*math.exp(-yaw/.15)+1.85*math.exp(-d.mean()/.097)-.93*min(miss,.5)
       -8.1*tilt-.83*spin-39*height-.74*impact-1.7*slip+.84*rhythm-.26*min(quiet,.35))
    return value,miss

def evaluate(job):
    mod,task,p,s=job
    r=rollout(s,mod,p)
    val,err=loss(r) if task=='flow' else importlib.import_module(task).objective(r)
    return [val,r.n,not r.fall,err]

def evolve(a):
    mod=importlib.import_module(a.mod)
    folder=HERE/'run'/a.id
    folder.mkdir(exist_ok=True,parents=True)
    n=len(mod.INIT); lam=a.pop; mu=lam//2
    weights=np.log((mu+.5)/np.arange(1,mu+1))
    weights/=sum(weights)
    eff=1./(weights@weights)
    cs=(eff+2.)/(n+eff+5)
    cc=(4+eff/n)/(n+4+2*eff/n)
    c1=2/((n+1.3)**2+eff)
    cm=min(1-c1,2*(eff-2+1/eff)/((n+2)**2+eff))
    damp=1+cs+2*max(0,math.sqrt((eff-1)/(n+1))-1)
    chi=math.sqrt(n)*(1-1/(4*n)+1/(21*n*n))
    path=folder/'state.npz'
    rng=np.random.default_rng(a.seed)
    original=np.asarray(mod.INIT,dtype=float).copy()
    scale=np.asarray(mod.SCALE,dtype=float).copy()
    origin=np.load(HERE/'run'/a.base/'best.npy') if a.base else original.copy()
    if a.mask:
        mask=[int(x) for x in a.mask.split(',')]
        scale[[i for i in range(n) if i not in mask]]=0
    start=0;steps=0;valid_steps=0
    best=origin.copy(); value=-1e6
    mean=np.zeros(n); C=np.eye(n); pc=np.zeros(n); ps=np.zeros(n); sigma=a.sigma
    cfg=vars(a).copy()
    for key in ('resume','generations','workers'):cfg.pop(key)
    files=[Path(__file__),HERE/'sim17e.py',HERE/(a.mod+'.py'),TRAIN/'p17/reflex.py',TRAIN/'p17/run/mixed/best.npy',TRAIN/'p16/cadence.py',TRAIN/'p16/move.py',TRAIN/'g1_env.py',ROOT/'ASTERIA/assets/unitree_g1/g1.xml']
    cfg['hashes']={str(p.relative_to(HERE.parents[1])):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    validation=make_cases(a.task,np.random.default_rng(a.seed+5452),100,a.valid,True)
    if a.resume:
        assert cfg==json.loads((folder/'config.json').read_text())
        with np.load(path) as saved:
            rng.bit_generator.state=json.loads(str(saved['rng']))
            start,steps,valid_steps=[int(saved[k]) for k in ('iteration','steps','valid_steps')]
            origin,scale,mean,C,pc,ps,best=[saved[k] for k in ('origin','scale','mean','C','pc','ps','best')]
            sigma,value=float(saved['sigma']),float(saved['value'])
    else:
        if any(folder.iterdir()):raise FileExistsError(folder)
        (folder/'config.json').write_text(json.dumps(cfg,indent=2))
        np.save(folder/'initial.npy',origin)
    clock=time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        def metrics(policies,cases):
            jobs=[(a.mod,a.task,p,s) for p in policies for s in cases]
            result=np.array(list(pool.map(evaluate,jobs))).reshape(len(policies),len(cases),4)
            return result.mean(axis=1),int(result[:,:,1].sum())
        if not start:
            init,v=metrics([origin],validation)
            valid_steps+=v
            value=init[0,0]
            np.save(folder/'best.npy',origin)
            np.save(folder/'initial_dev.npy',init)
            print('initial',init,'validation steps',v,flush=True)
        for i in range(start,start+a.generations):
            cases=make_cases(a.task,rng,i,a.batch)
            eig,Q=np.linalg.eigh(C)
            sd=np.sqrt(np.maximum(eig,1e-12)); mat=Q*sd
            z=rng.normal(size=((lam+1)//2,n)); z=np.vstack([z,-z])[:lam]
            moves=z@mat.T
            x=mean+sigma*moves
            pop=origin+x*scale
            result,v=metrics(pop,cases);steps+=v
            idx=np.argsort(-result[:,0])
            y=moves[idx[:mu]]
            direction=weights@y
            mean+=sigma*direction
            ps=(1-cs)*ps+math.sqrt(cs*(2-cs)*eff)*(Q@((Q.T@direction)/sd))
            rise=np.linalg.norm(ps)/math.sqrt(1-(1-cs)**(2*i+2))/chi < 1.4+2/(n+1)
            pc=(1-cc)*pc+int(rise)*math.sqrt(cc*(2-cc)*eff)*direction
            C=(1-c1-cm+c1*(not rise)*cc*(2-cc))*C+c1*np.outer(pc,pc)+cm*((y.T*weights)@y)
            sigma=float(np.clip(sigma*math.exp(cs/damp*(np.linalg.norm(ps)/chi-1)),.055,1.45))
            center=origin+mean*scale
            report={}
            if (i+1)%a.interval==0 or (i+1)==start+a.generations or i==0:
                candidates=[center,pop[idx[0]]]
                dev,v=metrics(candidates,validation);valid_steps+=v
                report['dev']=dev.tolist()
                j=int(np.argmax(dev[:,0]))
                if dev[j,0]>value:
                    best=candidates[j].copy()
                    value=float(dev[j,0])
                    np.save(folder/'best.npy',best)
                np.save(folder/'mean.npy',center)
            data=dict(iteration=i+1,steps=steps,valid_steps=valid_steps,mean=mean,C=C,pc=pc,ps=ps,
                      origin=origin,scale=scale,sigma=sigma,best=best,value=value,
                      rng=json.dumps(rng.bit_generator.state))
            np.savez(folder/'new.npz',**data)
            os.replace(folder/'new.npz',path)
            rec=dict(iteration=i+1,steps=steps,valid_steps=valid_steps,sigma=sigma,score_mean=result[:,0].mean(),
                top=result[idx[0]].tolist(),survived=result[:,2].mean(),best_dev=value,
                delta=float(np.linalg.norm(best-origin)),elapsed=time.perf_counter()-clock,**report)
            with (folder/'progress.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
            print('%d: %d + %d steps | avg %.3f top %.3f alive %.2f | dev %.3f | scale %.3f (%.1fs)'%(
                 i+1,steps,valid_steps,rec['score_mean'],rec['top'][0],rec['survived'],value,sigma,rec['elapsed']),flush=True)
    print('best',best.round(6),flush=True)



if __name__=='__main__':
    c=argparse.ArgumentParser()
    c.add_argument('--stage',default='flow')
    c.add_argument('--id')
    c.add_argument('--workers',type=int,default=7)
    c.add_argument('--generations',type=int,default=34)
    c.add_argument('--pop',type=int,default=12)
    c.add_argument('--batch',type=int,default=3)
    c.add_argument('--seed',type=int,default=170901)
    c.add_argument('--valid',type=int,default=10)
    c.add_argument('--sigma',type=float,default=.67)
    c.add_argument('--interval',type=int,default=5)
    c.add_argument('--resume',action='store_true')
    c.add_argument('--base',default='')
    c.add_argument('--mask',default='')
    a=c.parse_args();a.task=a.mod=a.stage
    if not a.id:a.id=a.stage
    evolve(a)
