"""Optimize the coordinated, post-impulse whole-body response on original free G1."""
from core111 import *
from fit110 import quality
import importlib,argparse
def make_cases(task,rng,it,count,valid=False):
    stage=6340000 if valid else 6200000
    cases=[]
    for i in range(count):
        seed=stage+10*int(rng.integers(0,8000))+i%10
        s=spec_at(seed)
        if i%4==3:
            # Exposure just before / during deceleration.
            s['pulses'][0][0]=s['b']+int(rng.integers(-9,9))
        if i%4==2:
            s['pulses'][0][2]=float(rng.uniform(65,115))*(1 if it%2 else -1)
        cases.append(s)
    return cases
def evaluate(job):
    mod,task,p,s=job
    r=rollout(s,importlib.import_module(mod).Controller,p)
    val,err=quality(r)
    start=s['pulses'][0][0]
    if not r.fall:
        m=summarize(r)
        a=r.q[:,19:]-STAND[12:]-r.human
        joint=a[start+38:start+88]
        post=float(np.rad2deg(np.sqrt(np.mean(joint**2))))
        # Limit arm jerks and reward completion of the ongoing gesture.
        vel=r.u[start:start+60,21:]
        jerk=np.sqrt(np.mean(np.diff(vel,n=2,axis=0)**2))/(DT*DT)
        dev=np.sqrt(np.mean(np.square(a[start+6:start+21,4::7])))
        after=r.t[start+32:]
        val+=1.25*m['precise']+1.1*m['stopped']-0.32*post-.004*jerk
        val-=1.25*max(0.,dev-.30)+.6*max(0.,.085-dev)
        val-=1.5*float(np.linalg.norm(after[:,:2]-r.ref[start+32:,:2],axis=1).mean())
        val-=.07*max(0.,m['peak_deg']-7.)+.055*float(np.degrees(after[:,4].mean()))
    return [val,r.n,not r.fall,err]
def evolve(a):
    mod=importlib.import_module(a.mod)
    folder=R/a.id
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
    origin=np.load(R/a.base/'best.npy') if a.base else original.copy()
    if a.mask:
        mask=[int(x) for x in a.mask.split(',')]
        scale[[i for i in range(n) if i not in mask]]=0
    start=0;steps=0;valid_steps=0
    best=origin.copy(); value=-1e6
    mean=np.zeros(n); C=np.eye(n); pc=np.zeros(n); ps=np.zeros(n); sigma=a.sigma
    cfg=vars(a).copy()
    for key in ('resume','generations','workers'):cfg.pop(key)
    files=[Path(__file__),P/'core111.py',P/'signals111.py',R/'student.npz',OUT/'final.npz',HOME/'preview110.py',HOME/'landing110.py',HOME/'tasks110.py',HOME/'common110.py',HOME/'observer110.py',Path(mod.__file__),RUN/'final.npz',HERE/'protect19.py',RUN/'strideA/best.npy',HERE/'stride19.py',HERE/'sim19.py',HERE/'practice19.py',HERE/'motion19.py',HERE/'space19.py',RUN/'target.npy',TRAIN/'p18/actor18.py',TRAIN/'p18/run/chosen.npy',TRAIN/'p18/run/fit/human.npz',TRAIN/'p18/work_bridge/best.npy',TRAIN/'p17e/run/guard/best.npy',ROOT/'ASTERIA/assets/unitree_g1/g1.xml']
    if a.stage=='paired':files.extend([HERE/'coordination.py',HERE/'work_coord/best.npy'])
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
                np.savez(folder/('dev_%03d.npz'%(i+1)),score=dev,center=center,elite=pop[idx[0]])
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
    c.add_argument('--stage',default='coord')
    c.add_argument('--id')
    c.add_argument('--mod',default='student111')
    c.add_argument('--workers',type=int,default=10)
    c.add_argument('--generations',type=int,default=18)
    c.add_argument('--pop',type=int,default=12)
    c.add_argument('--batch',type=int,default=3)
    c.add_argument('--seed',type=int,default=111045)
    c.add_argument('--valid',type=int,default=12)
    c.add_argument('--sigma',type=float,default=.67)
    c.add_argument('--interval',type=int,default=5)
    c.add_argument('--resume',action='store_true')
    c.add_argument('--base',default='')
    c.add_argument('--mask',default='')
    a=c.parse_args();a.task=a.stage
    if not a.id:a.id=a.stage
    evolve(a)
