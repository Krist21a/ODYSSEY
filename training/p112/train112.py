"""CMA-ES on common paired pushes, turns, braking and repeated impulse recovery."""
from core112 import *
from fit110 import quality
import importlib,argparse
def make_cases(task,rng,it,count,valid=False):
    start=7811000 if valid else 7710000+it*40
    cases=[]
    for j in range(count):
        seed=start+j
        v=rng.uniform(.18,.258)
        w=rng.uniform(.131,.233)*rng.choice([-1,1]) if (it+j)%4 else 0.
        brake=(it+j)%4==2
        multi=(it+j)%4==1
        t=int(rng.integers(54,106))
        a=rng.uniform(51,122)*rng.choice([-1,1]) if j%2==0 else rng.uniform(-180,180)
        pulse=[[t,rng.uniform(4.5,8.25),a]]
        if brake:
            n=141;pulse[0][0]=n+25+int(rng.integers(-10,8));seg=[(n,v,w)]
        elif multi:
            pulse.append([t+114,rng.uniform(4.,7.3),rng.uniform(-179,179)])
            n=t+225;seg=[(t+30,v,w),(n-t-30,.218,-w)]
        else:
            n=t+113;seg=[(t+35,v,w),(78,.219,-w)]
        s=motion(seed,seg,pulse,float(rng.uniform(.41,.805)),25,91)
        a,b,c=map(int,rng.permutation(np.arange(1,8))[:3])
        if j!=0 or it%2==0:s['cues']=[[28,78,a],[78,146,b],[146,s['b']+5,c]]
        cases.append(s)
    return cases
def evaluate(job):
    mod,task,p,s=job
    drivers=[]
    def create(x):
        c=importlib.import_module(mod).Controller(x);drivers.append(c);return c
    r=rollout(s,create,p)
    val,err=quality(r)
    if not r.fall:
        t=s['pulses'][0][0]
        win=np.zeros(r.n+1,bool)
        for j in s['pulses']:win[j[0]+1:j[0]+57]=True
        # Direct MuJoCo centroidal objective, independently recomputed after each simulated rollout.
        h=np.array([local_h(centroid(r.q[i],r.u[i]),r.q[i]) for i in np.flatnonzero(win)])
        h0=reference_at(r)[win]@drivers[0].ref12
        excess=np.sqrt(np.mean(np.sum((h-h0)**2,axis=1)))
        cost=np.linalg.norm(h,axis=1)
        m=summarize(r)
        post=np.rad2deg(np.sqrt(np.mean((r.q[t:,19:]-STAND[12:]-r.human[t:])**2)))
        rough=np.sqrt(np.mean(np.diff(r.u[t:,21:],n=2,axis=0)**2))/DT**2
        val+=1.45*m['precise']+.70*m['done']-.22*post-.004*rough
        val-=1.6*excess+.55*np.percentile(cost,95)+.43*float(cost.mean())
    return [val,r.n,not r.fall,err]
def evolve(a):
    mod=importlib.import_module(a.mod)
    folder=STORE/a.id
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
    origin=np.load(STORE/a.base/'best.npy') if a.base else original.copy()
    if a.mask:
        mask=[int(x) for x in a.mask.split(',')]
        scale[[i for i in range(n) if i not in mask]]=0
    start=0;steps=0;valid_steps=0
    best=origin.copy(); value=-1e6
    mean=np.zeros(n); C=np.eye(n); pc=np.zeros(n); ps=np.zeros(n); sigma=a.sigma
    cfg=vars(a).copy()
    for key in ('resume','generations','workers'):cfg.pop(key)
    files=[Path(__file__),HERE12/'core112.py',HERE12/'balance112.py',STORE/'free.npz',R/'student.npz',R/'final.npz',P/'student111.py',P/'release111.py',HOME/'preview110.py',HOME/'observer110.py',OUT/'final.npz',HERE/'sim19.py',ROOT/'ASTERIA/assets/unitree_g1/g1.xml']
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
    c.add_argument('--stage',default='balance')
    c.add_argument('--id')
    c.add_argument('--mod',default='balance112')
    c.add_argument('--workers',type=int,default=10)
    c.add_argument('--generations',type=int,default=18)
    c.add_argument('--pop',type=int,default=12)
    c.add_argument('--batch',type=int,default=3)
    c.add_argument('--seed',type=int,default=112045)
    c.add_argument('--valid',type=int,default=12)
    c.add_argument('--sigma',type=float,default=.67)
    c.add_argument('--interval',type=int,default=5)
    c.add_argument('--resume',action='store_true')
    c.add_argument('--base',default='')
    c.add_argument('--mask',default='')
    a=c.parse_args();a.task=a.stage
    if not a.id:a.id=a.stage
    evolve(a)
