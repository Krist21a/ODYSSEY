"""Paired CMA-ES search. Optimizer derived from the local P1.6 fit.py."""
from lab import *
import argparse
def make_cases(task,rng,it,count,valid=False):
    if task!='reflex':return importlib.import_module(task+'_task').cases(rng,it,count,valid)
    result=[]
    for j in range(count):
        seed=int(rng.integers(100000,120000) if valid else rng.integers(121000,164000))
        i=j if valid else j+it
        n=248 if valid else (180 if it<10 else 206)
        v=float(rng.uniform(.163,.228));w=[0.,.28,0.,-.29][i%4]
        mu=.6 if i%3==0 else float(rng.uniform(.34,.89))
        t=int(rng.integers(40,78));mag=float(rng.uniform(4.1,10.8));degree=float(rng.uniform(-180,180))
        if valid:
            degree=[180,0,90,-90,140,-40,-150,120,45,-90,180,0,60,-130,0,0][j]
            mag=[9.,7.,7.,7.,9.,8.,10.,8.,6.,5.,6.,5.,6.,6.,0.,0.][j]
            mu=[.6,.42,.75,.54][j%4]
        hits=[[t,mag,degree]] if mag else []
        if (valid and 8<=j<=13) or (not valid and it>=5 and j==1):
            hits.append([t+int(rng.integers(38,60)),float(rng.uniform(3.,6.)),degree+140])
        if not valid and it%4==0 and j==2:hits=[]
        result.append(case(seed,v,w,hits,n,22,48 if valid else 32,mu=mu))
    return result

def evaluate(job):
    mod,task,p,s=job
    r=rollout(s,mod,p)
    score=loss_score(r,s) if task=='reflex' else importlib.import_module(task+'_task').score(r,s)
    return [score,len(r[0])-1,not r[4],r[0][:,9].sum()]

def evolve(a):
    mod=importlib.import_module(a.mod)
    folder=HERE/'run'/a.id
    folder.mkdir(exist_ok=True,parents=True)
    n=len(mod.DEFAULT); lam=a.pop; mu=lam//2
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
    original=np.asarray(mod.DEFAULT,dtype=float).copy()
    scale=np.asarray(mod.SIGMA,dtype=float).copy()
    origin=np.load(HERE/'run'/a.base/'best.npy') if a.base else original.copy()
    if a.mask:
        mask=[int(x) for x in a.mask.split(',')]
        scale[[i for i in range(n) if i not in mask]]=0
    start=0;steps=0;valid_steps=0
    best=origin.copy(); value=-1e6
    mean=np.zeros(n); C=np.eye(n); pc=np.zeros(n); ps=np.zeros(n); sigma=a.sigma
    cfg=vars(a).copy()
    for key in ('resume','generations','workers'):cfg.pop(key)
    files=[Path(__file__),HERE/'lab.py',HERE/'reflex.py',HERE/(a.mod+'.py'),HERE.parent/'g1_env.py',ASSET/'g1.xml', BASE/'move.py',BASE/'cadence.py',BASE/'run/stride/best.npy',BASE/'run/turn/best.npy']
    if a.mod!='reflex':files += [HERE/(a.mod+'_task.py'),RUN/'joint/best.npy']
    if a.mod=='terrain':files.append(HERE/'field.py')
    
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
    cli=argparse.ArgumentParser()
    cli.add_argument('--stage',default='joint',choices=['joint','terrain','lunar','mixed'])
    cli.add_argument('--generations',type=int,default=25)
    cli.add_argument('--workers',type=int,default=9)
    cli.add_argument('--resume',action='store_true')
    a=cli.parse_args()
    configs={'joint':('reflex',17301,14,3,.60,16),'lunar':('lunar',17304,14,3,.64,12),
             'terrain':('terrain',17303,12,3,.67,10),'mixed':('mixed',17302,14,4,.64,12)}
    a.mod,a.seed,a.pop,a.batch,a.sigma,a.valid=configs[a.stage]
    a.task=a.mod;a.id=a.stage;a.interval=5;a.base='';a.mask=''
    evolve(a)
