"""Train a command-conditioned kinetic correction on MuJoCo, never on evaluation tapes."""
from pathlib import Path
import os,sys,time,json,hashlib,argparse,math
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HOME=Path(__file__).resolve().parent
P19=HOME.parent;T=P19.parent
sys.path[:0]=[str(o) for o in (P19,T/'p18',T/'p17e',T/'p17',T/'p16',T)]
import actor18,sim18,coordination
from coordination import INIT,SCALE
from measures import summarize
from space18 import DT,STAND
def scene(seed,count,long=False,first=0):
    rng=np.random.default_rng(seed);cases=[]
    for j in range(count):
        k=(j+first)%8
        n=int(rng.integers(88,117) if long else rng.integers(58,83))
        v=float(rng.uniform(.167,.25))
        w=float(rng.uniform(.158,.298))*(1 if k%2 else -1.)
        p=int(rng.integers(72,94) if long else rng.integers(58,74))
        parts=[(n,v,w if k in (1,2,5,6) else 0.),(n+7,v*.945,-w if k in (0,1,2,3,6) else 0.)]
        if k in (1,3,4,6):parts.insert(1,(p,0.,0.))
        if long and k in (2,4,7):parts.append((73,.245,.0))
        end=25+sum(f[0] for f in parts)
        hits=[]
        if k in (2,6):
            hits=[(int(rng.integers(46,n+29)),float(rng.uniform(3.1,6.45)),float(rng.uniform(-180.,180.)))]
        s=sim18.motion(seed+j,parts,hits,float(rng.uniform(.425,.81)),25,96 if long else 78)
        order=rng.permutation(np.arange(1,8))
        if k in (3,5):order[1]=0
        if k==0:order[:3]=[3,4,5]
        if k==1:order[:3]=[1,6,7]
        if k==6:order[:3]=[7,5,6]
        a=int(rng.integers(16,43));b=end+int(rng.integers(-9,17));cues=[]
        for idx in order:
            if a>=b-14:break
            duration=int(rng.integers(35,53) if k in (1,4,7) else rng.integers(53,86))
            c=min(b,a+duration)
            cues.append([a,c,int(idx)]);a=c
        s['cues']=cues
        cases.append(s)
    return cases
def build(p,mode):
    if mode=='coordinated':return coordination.Controller(p=p)
    return actor18.Controller(p,mode)
def simulate(s,p):
    # sim18 takes a controller factory as a module global. Only this worker
    # uses the override; restore the original immediately after the rollout.
    factory=sim18.Controller
    try:
        sim18.Controller=build
        return sim18.rollout(s,'actor18' if p is None else 'coordinated',p)
    finally:sim18.Controller=factory
def rms(x):return float(np.sqrt(np.mean(x*x))) if x.size else 0.
KEYS=['score','n','alive','quiet','precise','error_cm','yaw_deg','path_cm','pose_deg',
      'arm_jerk','waist_jerk','release_jerk','settle_s','slip_mm','tail_jerk','all_jerk','tilt','arm_rate']
def metrics(r):
    m=summarize(r);n=r.n
    h=r.human;active=r.cues>0
    pose=math.degrees(rms((r.q[:,19:]-STAND[12:]-h)[active]))
    jerk=np.diff(r.u[:,6:],n=2,axis=0)/DT**2
    changes=np.flatnonzero(np.diff(r.cues)!=0)+1
    idx=np.arange(2,n+1)
    mask=np.zeros(len(jerk),bool);release=mask.copy()
    for c in changes:
        use=(idx>c)&(idx<=c+35)
        mask|=use
        if not r.cues[c]:release|=use
    arm=rms(jerk[mask,15:]);waist=rms(jerk[mask,12:15]);finish=rms(jerk[release,15:])
    tail=rms(jerk[-20:]);alljerk=rms(jerk[mask])
    energy=rms(r.t[25:,4])
    speed=float(np.percentile(abs(r.u[10:,21:]),99.8)) if n>=12 else 0.
    quiet=m['stopped']*m['pause_ok']
    err=m['error_cm'];yaw=m['yaw_deg'];path=m['path_mean_cm'] or 50.
    settle=m['settle_s'] if m['settle_s'] is not None else 2.4
    e=math.exp
    reward=2.1*n/r.s['n']+2.6*int(m['alive'])+1.08*quiet+.85*m['precise']
    reward+=1.15*e(-err/4.4)+.73*e(-yaw/7.8)+1.26*e(-path/8.9)
    reward+=1.96*e(-pose/2.52)+.97*e(-arm/95)+.48*e(-waist/168)
    reward+=1.10*e(-finish/91)+.48*e(-alljerk/500)+.40*e(-tail/34)
    reward-=.23*settle+7.5*energy+.0016*m['slip_mm']+.058*speed
    if r.fall:reward=-4.+6*n/r.s['n']
    return [reward,n,m['alive'],quiet,m['precise'],err,yaw,path,pose,arm,waist,finish,settle,m['slip_mm'],tail,alljerk,energy,speed]
def job(arg):
    p,s=arg
    return metrics(simulate(s,p))
def assess(rows):
    d={}
    for i,k in enumerate(KEYS):
        vals=rows[:,i]
        if k in ('n','alive','quiet','precise'):d[k]=int(np.sum(vals))
        elif k=='score':d[k]=float(np.mean(vals))
        else:d[k]=round(float(np.median(vals)),5)
    return d
def panel(pool,params,specs):
    results=np.array(list(pool.map(job,[(p,s) for p in params for s in specs]))).reshape(len(params),len(specs),-1)
    assert np.isfinite(results).all()
    return results,int(results[:,:,1].sum())
def train(a):
    d=HOME/a.name
    d.mkdir(parents=True,exist_ok=False)
    dev=scene(3107210,a.dev,True)
    rng=np.random.default_rng(3100007)
    cfg=dict(args=vars(a),dev=dev,keys=KEYS,seed=3100007,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),P19/'coordination.py',T/'p18/actor18.py',T/'p18/run/chosen.npy')})
    (d/'config.json').write_text(json.dumps(cfg,indent=1))
    origin=INIT.copy();n=len(origin)
    lam=a.pop;mu=lam//2
    weights=np.log((mu+.5)/np.arange(1,mu+1));weights/=weights.sum()
    eff=1./(weights@weights)
    cs=(eff+2.)/(n+eff+5);cc=(4+eff/n)/(n+4+2*eff/n)
    c1=2/((n+1.3)**2+eff);cm=min(1-c1,2*(eff-2+1/eff)/((n+2)**2+eff))
    damp=1+cs+2*max(0,math.sqrt((eff-1)/(n+1))-1)
    chi=math.sqrt(n)*(1-1/(4*n)+1/(21*n*n))
    mean=np.zeros(n);C=np.eye(n);pc=np.zeros(n);ps=np.zeros(n);sigma=a.sigma
    wall=time.perf_counter();steps=valid_steps=0
    with ProcessPoolExecutor(max_workers=3) as pool:
        base,valid_steps=panel(pool,[None,origin],dev)
        np.save(d/'initial.npy',origin);np.save(d/'base.npy',base)
        best=origin.copy();value=base[1,:,0].mean();np.save(d/'best.npy',best)
        print('P18',assess(base[0]),'prior',assess(base[1]),flush=True)
        for it in range(1,a.generations+1):
            batch=scene(3101010+it*10,a.batch,False,(it-1)*a.batch)
            eig,Q=np.linalg.eigh(C);sd=np.sqrt(np.maximum(eig,1e-12))
            z=rng.normal(size=((lam+1)//2,n));z=np.vstack([z,-z])[:lam]
            moves=z@(Q*sd).T;pop=origin+(mean+sigma*moves)*SCALE
            results,k=panel(pool,pop,batch);steps+=k
            rank=results[:,:,0].mean(1);idx=np.argsort(-rank)
            y=moves[idx[:mu]];direction=weights@y;mean+=sigma*direction
            ps=(1-cs)*ps+math.sqrt(cs*(2-cs)*eff)*(Q@((Q.T@direction)/sd))
            rise=np.linalg.norm(ps)/math.sqrt(1-(1-cs)**(2*it))/chi<1.4+2/(n+1)
            pc=(1-cc)*pc+int(rise)*math.sqrt(cc*(2-cc)*eff)*direction
            C=(1-c1-cm+c1*(not rise)*cc*(2-cc))*C+c1*np.outer(pc,pc)+cm*((y.T*weights)@y)
            sigma=float(np.clip(sigma*math.exp(cs/damp*(np.linalg.norm(ps)/chi-1)),.055,1.35))
            avg=origin+mean*SCALE
            report={}
            if it==1 or it%a.interval==0 or it==a.generations:
                choices=np.stack([avg,pop[idx[0]]])
                tests,v=panel(pool,choices,dev);valid_steps+=v
                np.savez(d/f'check_{it}.npz',candidate=choices,results=tests)
                report['dev']=[assess(r) for r in tests]
                k=int(np.argmax(tests[:,:,0].mean(1)))
                if report['dev'][k]['score']>value:
                    best=choices[k].copy();value=report['dev'][k]['score']
                    np.save(d/'best.npy',best)
                print('dev',report['dev'][k],flush=True)
            rec=dict(iteration=it,steps=steps,valid_steps=valid_steps,best_dev=float(value),score=float(rank.mean()),sigma=sigma,elapsed=time.perf_counter()-wall,**report)
            with (d/'progress.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
            np.savez(d/'temp.npz',iteration=it,steps=steps,valid_steps=valid_steps,mean=mean,C=C,pc=pc,ps=ps,sigma=sigma,best=best,value=value,origin=origin,spread=SCALE,rng=json.dumps(rng.bit_generator.state))
            os.replace(d/'temp.npz',d/'state.npz')
            print(it,steps,round(value,5),round(sigma,3),round(rec['elapsed'],1),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('name')
    a.add_argument('--generations',type=int,default=18)
    a.add_argument('--pop',type=int,default=10)
    a.add_argument('--batch',type=int,default=3)
    a.add_argument('--dev',type=int,default=8)
    a.add_argument('--interval',type=int,default=5)
    a.add_argument('--sigma',type=float,default=.55)
    train(a.parse_args())
