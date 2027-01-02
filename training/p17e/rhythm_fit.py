"""Mirrored CMA for adaptive gait. Fixed seeds only on development cases."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'p17'),str(HERE.parent/'p16'),str(HERE.parent)]
from scores import *
import rhythm as policy
import argparse
STORE=policy.STORE
def scenario(job):
    p,s=job
    r=rollout(s,'rhythm_blend' if len(p)>24 else 'rhythm',p)
    t,c,f,l,fall,*_=r
    n=len(t)-1;a=s['a'];b=s['b'];v=s['v'];w=s['w'];h=s['n']
    goalxy=goal(s,np.repeat(t[:1],h+1,axis=0))
    dd=t[:,[0,1,3]]-goalxy[:len(t)]
    end=np.linalg.norm(t[-1,:2]-goalxy[-1,:2])
    yaw=abs(t[-1,3]-goalxy[-1,-1])
    slip=t[:,9].sum()
    covered=min(n,b)
    idx=slice(a+15,covered)
    tilted=t[idx,4]
    steady=bool(not fall and t[-10:,4].max()<.09 and t[-10:,10].mean()<.08 and c[-10:].all())
    fitness=4.3*(n-a)/(h-a)+2.75*int(not fall)+1.1*steady
    fit=lambda x: float(np.exp(-x))
    if len(tilted):
        fitness+=2.25*np.mean(np.exp(-9*np.linalg.norm(dd[idx,0:2],axis=1)-2*abs(dd[idx,2])))
        fitness+=1.4*np.mean(np.exp(-90*tilted**2))
        fitness+=.85*np.mean(np.exp(-1.7*abs(t[idx,8])))
        # discourage sliding and excessive vertical bounce
        fitness+=.58*fit(85*np.std(t[idx,2]))
        fitness+=.35*fit(20*abs(np.percentile(l[idx],.86*100)-.019))
        fitness-=.62*fit(abs(.5-c[idx].mean())*2.)
    fitness+=2.8*fit(10.0*end)+1.7*fit(3.3*yaw)
    fitness+=.90*fit(t[-10:,10].mean()*7+9*t[-10:,4].mean())*(not fall)
    fitness-=min(2.,6*slip)
    if len(p)>24:
        fitness+=2.5*fit(12.0*end)+1.3*fit(4*yaw)
        fitness+=.83*fit(9*t[-10:,10].mean())*(not fall)
    return [fitness,n,not fall,steady,end,yaw,slip,float(end<=.1 and yaw<=.18 and steady)]
def specs(seed,rows,round=0):
    rng=np.random.default_rng(seed)
    out=[]
    for i,(v,w,j,amp,ang) in enumerate(rows):
        out.append(case(seed+i,v,w,[(68,amp,ang)] if amp else [],j,23,49,9.81,rng.uniform(.48,.72)))
    return out
def pilots(e):
    lst=[]
    for T,K,L,D,S,F in [( .352,.34,1.025,.188,.16,1.04),(.34,.39,.92,.19,.22,.98),(.32,.32,.90,.15,.15,.97),(.345,.37,.90,.16,.32,.97),(.35,.34,.73,.13,.25,.98),(.34,.37,.98,.145,.3,.95),(.345,.36,.81,.17,.26,.97),(.348,.395,.84,.183,.22,1.)]:
        p=policy.INIT.copy()
        p[[0,1,3,11,5,4]]=T,K,L,D,S,F
        lst.append(p)
    cases=specs(1104200,[(.19,.25,198,0,0),(.265,.0,200,0,0),(.32,-.24,192,0,0),(.39,0,183,0,0)])
    results=np.array(list(e.map(scenario,[(p,s) for p in lst for s in cases]))).reshape(len(lst),len(cases),-1)
    np.savez(STORE/'pilot.npz',population=lst,results=results)
    print(np.round(results[:,:,[0,1,4,5]],2))
    print(results.mean(1)[:,0])
    return lst[results.mean(1)[:,0].argmax()]
def training_specs(rng,gen):
    seed=int(rng.integers(1110000,1150000))
    w=.23 if gen%2==0 else -.23
    rows=[(rng.uniform(.17,.24),w if gen%4 else 0.,int(rng.integers(178,215)),0,0),
          (rng.uniform(.28,.38),0. if gen%3 else -w,int(rng.integers(162,197)),0,0),
          (rng.uniform(.18,.265),-w if gen%2 else 0.,int(rng.integers(185,207)),rng.uniform(2.5,6.5),float(rng.uniform(-180,180)))]
    return specs(seed,rows)
def fit(a):
    STORE.mkdir(exist_ok=True)
    rng=np.random.default_rng(1161829)
    dev=specs(1167000,[(.19,.0,261,0,0),(.22,.26,248,0,0),(.245,-.26,235,0,0),(.30,.0,239,0,0),
       (.33,-.2,225,0,0),(.385,0,241,0,0),(.19,-.22,262,6.,90.),(.21,.0,236,7.,-170.)])
    t0=time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        def score(ps,ss):
            return np.array(list(pool.map(scenario,[(p,s) for p in ps for s in ss]))).reshape(len(ps),len(ss),-1)
        dest=STORE/a.id
        dest.mkdir(exist_ok=True)
        if (dest/'state.npz').exists():raise FileExistsError(dest)
        candidate=pilots(pool) if a.pilot else np.load(STORE/a.init/'best.npy') if a.init else policy.INIT.copy()
        origin=candidate.copy()
        n=len(candidate);lam=a.pop;mu=lam//2
        scale=policy.SCALE
        if n>24:
            from rhythm_blend import SPREAD
            scale=np.r_[policy.SCALE*.46,SPREAD]
        w=np.log((mu+.5)/np.arange(1,mu+1));w/=w.sum()
        me=1/(w@w)
        cs=(me+2)/(n+me+5);cc=(4+me/n)/(n+4+2*me/n)
        c1=2/((n+1.3)**2+me);cm=min(1-c1,2*(me-2+1/me)/((n+2)**2+me))
        damp=1+cs+2*max(0,math.sqrt((me-1)/(n+1))-1)
        chi=math.sqrt(n)*(1-1/(4*n)+1/(21*n*n))
        bestdev=score([origin],dev)[0];val=bestdev[:,0].mean()
        best=origin.copy()
        m=np.zeros(n);C=np.eye(n);pc=m.copy();ps=m.copy();sigma=a.sigma
        steps=0;valid=int(bestdev[:,1].sum())
        print('initial',origin.round(3),val,bestdev.round(2),time.perf_counter()-t0,flush=True)
        np.save(dest/'initial.npy',origin);np.save(dest/'best.npy',origin)
        (dest/'args.json').write_text(encode(vars(a)))
        for g in range(a.gens):
            ev,Q=np.linalg.eigh(C);sd=np.sqrt(np.maximum(1.e-12,ev));L=Q*sd
            z=rng.normal(size=(mu,n));Y=np.concatenate((z,-z))@L.T
            x=m+sigma*Y;samples=origin+scale*x
            cases=training_specs(rng,g)
            if n>24:
                cases=specs(int(rng.integers(1172000,1180000)),
                            [(rng.uniform(.17,.27),[.26,-.26,0.][g%3],int(rng.integers(197,241)),0,0),
                             (rng.uniform(.29,.38),[.0,.21,-.21][g%3],int(rng.integers(175,230)),0,0),
                             (rng.uniform(.18,.29),[.22,-.22,.0][(g+1)%3],int(rng.integers(206,241)),rng.uniform(3.,7.),float(rng.uniform(-180.,180.)))])
            outcomes=score(samples,cases);steps+=int(outcomes[:,:,1].sum())
            values=outcomes[:,:,0].mean(1)
            idx=np.argsort(-values);elite=Y[idx[:mu]]
            direction=w@elite;m+=sigma*direction
            ps=(1-cs)*ps+math.sqrt(cs*(2-cs)*me)*(Q@((Q.T@direction)/sd))
            high=np.linalg.norm(ps)/math.sqrt(1-(1-cs)**(2*g+2))/chi < 1.4+2/(n+1)
            pc=(1-cc)*pc+int(high)*math.sqrt(cc*(2-cc)*me)*direction
            C=(1-c1-cm+c1*(not high)*cc*(2-cc))*C+c1*np.outer(pc,pc)+cm*((elite.T*w)@elite)
            sigma=float(np.clip(sigma*math.exp(cs/damp*(np.linalg.norm(ps)/chi-1)),.055,1.3))
            center=origin+m*scale
            if g%3==0 or g==a.gens-1:
                reps=[center,samples[idx[0]]]
                d=score(reps,dev);valid+=int(d[:,:,1].sum())
                win=np.argmax(d[:,:,0].mean(1))
                if d[win,:,0].mean()>val:
                    best=reps[win].copy();bestdev=d[win];val=d[win,:,0].mean()
                    np.save(dest/'best.npy',best)
                    print('best',best.round(4),bestdev[:,[0,1,4,5,7]].round(2),flush=True)
            rec=dict(generation=g+1,steps=steps,valid=valid,avg=values.mean(),top=values.max(),best=val,
                     acceptable=bestdev[:,7].sum(),elapsed=time.perf_counter()-t0,sigma=sigma)
            with (dest/'progress.jsonl').open('a') as f:f.write(encode(rec)+'\n')
            print('%02d %d+%d %.2f->%.2f DEV %.2f passes %d/8. %.1fs'%(g+1,steps,valid,rec['avg'],rec['top'],val,rec['acceptable'],rec['elapsed']),flush=True)
            np.savez(dest/'state.npz',rng=json.dumps(rng.bit_generator.state),origin=origin,center=center,C=C,mean=m,ps=ps,pc=pc,sigma=sigma,iteration=g+1,steps=steps,valid=valid,best=best,bestdev=bestdev)
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--pilot',action='store_true');arg.add_argument('--id',default='v1')
    arg.add_argument('--init',default='');arg.add_argument('--gens',type=int,default=24)
    arg.add_argument('--pop',type=int,default=10);arg.add_argument('--sigma',type=float,default=.58)
    fit(arg.parse_args())
