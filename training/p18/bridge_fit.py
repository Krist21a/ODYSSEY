"""Deterministic common-random-number CMA search for soft transitions."""
import os,sys,math,json,argparse,time,hashlib
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent/'p17e'),str(ROOT.parent/'p17'),str(ROOT.parent/'p16'),str(ROOT.parent)]
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sim17e import motion,rollout,DT
from measures import summarize
import bridge,guard
from bridge import START,SCALE,WORK

def panel(seed,n,stage='train',offset=0):
    rng=np.random.default_rng(seed)
    out=[]
    for j in range(n):
        k=(offset+j)%8
        w=rng.uniform(.19,.315)*(1 if (k+j//8)%2 else -1)
        v=float(rng.uniform(.167,.246))
        u=float(rng.uniform(.252,.308))
        long=stage!='train'
        first=int(rng.integers(74,107))+(36 if long else 0)
        pause=int(rng.integers(71,94))
        second=int(rng.integers(70,99))+(28 if long else 0)
        stop=int(rng.integers(84,103)) if long else 79
        pulses=[]
        if k in (0,3,6):
            parts=[(first,v,w if k!=6 else .0),(pause,.0,.0),(second,u if k==3 else v,-w)]
        elif k in (1,4,7):
            parts=[(first,v,0.),(int(second*.74),u,w),(int(first*.71),rng.uniform(.16,.202),-w)]
        else:
            parts=[(first+second//2, u if k==2 else v,w if k==2 else .0)]
        b=25+sum(int(x[0]) for x in parts)
        if k==5:pulses=[(int(rng.integers(49,b-18)),rng.uniform(4.9,8.55),rng.uniform(-180.,180.))]
        if k==2:pulses=[(b+int(rng.integers(-7,9)),rng.uniform(3.6,7.75),rng.uniform(-115.,115.))]
        if k==6 and long:pulses=[(b-second+20,rng.uniform(4.3,7.55),rng.uniform(-180.,180.))]
        out.append(motion(seed+j,parts,pulses,float(rng.uniform(.42,.81)),25,stop))
    return out

def rms(x):
    return float(np.sqrt(np.mean(x*x))) if x.size else 0.

def metrics(r):
    m=summarize(r);n=r.n
    q=r.q;t=r.t
    j=np.diff(r.u[:,6:],n=2,axis=0)/(DT*DT)
    a=np.diff(r.u[:,6:],axis=0)/DT
    action=np.diff(r.ctrl,n=2,axis=0)/(DT*DT)
    switches=np.flatnonzero(np.abs(np.diff(r.cmd,axis=0)).sum(1)>1e-5)+1
    near=np.zeros(len(j),bool);early=np.zeros(len(j),bool);rest=np.zeros(len(j),bool)
    for k in switches:
        near[k-1:k+18]=True
        early[k-1:k+5]=True
        if not np.any(r.cmd[k]):
            end=next((k2 for k2 in switches if k2>k),len(j)+1)
            rest[k+24:end-1]=True
    # Motion of the actual joints, distinct from finite differences of the command.
    leg=rms(j[near,:12]);arm=rms(j[near,15:]);waist=rms(j[near,12:15])
    quick=rms(j[early]);alljerk=rms(j[23:]);hold=rms(j[rest])
    ctrl=rms(action[near]);rot=rms(t[:,8])
    clearance=float(np.percentile(r.low[26:max(n,r.s['b'])],90)) if n>26 else 0.
    amp=m['arm_span_deg'] or 0.
    score=.65*math.exp(-leg/560)+.68*math.exp(-arm/76)+.51*math.exp(-waist/118)
    score+=.80*math.exp(-quick/377)+.56*math.exp(-alljerk/335)+.66*math.exp(-hold/60)
    score+=.46*math.exp(-ctrl/23.)+.43*math.exp(-rot/.53)
    natural=score
    mat=float(n/r.s['n'])
    good=float(m['stopped'] and m['pause_ok'])
    err,yaw=m['error_cm'],m['yaw_deg']
    score+=.29*min(1.,clearance/.013)+.20*min(1.,amp/13.)
    score+=.75*math.exp(-max(err-1.,0.)/4.5)+.46*math.exp(-max(yaw-1.6,0.)/6.)
    score+=.47*math.exp(-(m['path_mean_cm'] or 20.)/7.5)
    score+=1.5*mat+2.*m['alive']+1.45*good+.47*m['precise']
    score-=min(.47,m['slip_mm']*.003)
    return [score,n,m['alive'],good,m['precise'],err,yaw,natural,leg,waist,arm,quick,alljerk,hold,ctrl,rot,clearance,amp,rms(a[23:]),m['slip_mm']]
KEYS=['score','n','alive','quiet','precise','err_cm','yaw_deg','natural','leg','waist','arm','quick','jerk','rest','cmdacc','rotation','clearance','arm_rom','acc','slip']
def one(job):
    p,s=job
    return metrics(rollout(s,'guard' if p is None else 'bridge',p))
def summary(rows):
    out={}
    for i,key in enumerate(KEYS):
        vals=rows[:,i]
        if key in ('alive','quiet','precise','n'):out[key]=int(vals.sum())
        elif key in ('score','natural'):out[key]=round(float(vals.mean()),7)
        else:out[key]=round(float(np.median(vals)),6)
    return out
def get(pool,pop,batch):
    data=list(pool.map(one,[(p,s) for p in pop for s in batch]))
    x=np.array(data).reshape(len(pop),len(batch),-1)
    assert np.isfinite(x).all()
    return x,int(x[:,:,1].sum())

def train(a):
    root=WORK/a.name
    root.mkdir(parents=True,exist_ok=False)
    genes=START.copy() if a.origin is None else np.load(WORK/a.origin/'best.npy')
    spread=SCALE.copy()
    rng=np.random.default_rng(a.seed)
    valid=panel(a.dev,a.valid,'dev')
    cfg=dict(vars(a),valid_cases=valid,hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),ROOT/'bridge.py',ROOT.parent/'p17e'/'guard.py']})
    (root/'config.json').write_text(json.dumps(cfg,indent=1))
    lam=a.pop;mu=lam//2;n=len(genes)
    weights=np.log((mu+.5)/np.arange(1,mu+1));weights/=weights.sum()
    eff=1./(weights@weights)
    cs=(eff+2.)/(n+eff+5);cc=(4+eff/n)/(n+4+2*eff/n)
    c1=2/((n+1.3)**2+eff);cm=min(1-c1,2*(eff-2+1/eff)/((n+2)**2+eff))
    damp=1+cs+2*max(0,math.sqrt((eff-1)/(n+1))-1)
    chi=math.sqrt(n)*(1-1/(4*n)+1/(21*n*n))
    mean=np.zeros(n);C=np.eye(n);pc=np.zeros(n);ps=np.zeros(n);sigma=a.sigma
    wall=time.perf_counter()
    steps=valid_steps=0
    with ProcessPoolExecutor(max_workers=4) as pool:
        base,valid_steps=get(pool,[None,genes],valid)
        np.save(root/'initial.npy',genes);np.save(root/'pilot.npy',base)
        best=genes.copy();value=base[1,:,0].mean();np.save(root/'best.npy',best)
        print('guard',summary(base[0]),'prior',summary(base[1]),flush=True)
        for it in range(1,a.generations+1):
            batch=panel(a.train+it*20,a.batch,offset=(it-1)*a.batch)
            eig,Q=np.linalg.eigh(C);sd=np.sqrt(np.maximum(eig,1e-12))
            z=rng.normal(size=((lam+1)//2,n));z=np.vstack([z,-z])[:lam]
            moves=z@(Q*sd).T;pop=genes+(mean+sigma*moves)*spread
            results,k=get(pool,pop,batch);steps+=k
            rank=results[:,:,0].mean(1);idx=np.argsort(-rank)
            y=moves[idx[:mu]];direction=weights@y;mean+=sigma*direction
            ps=(1-cs)*ps+math.sqrt(cs*(2-cs)*eff)*(Q@((Q.T@direction)/sd))
            rise=np.linalg.norm(ps)/math.sqrt(1-(1-cs)**(2*it))/chi<1.4+2/(n+1)
            pc=(1-cc)*pc+int(rise)*math.sqrt(cc*(2-cc)*eff)*direction
            C=(1-c1-cm+c1*(not rise)*cc*(2-cc))*C+c1*np.outer(pc,pc)+cm*((y.T*weights)@y)
            sigma=float(np.clip(sigma*math.exp(cs/damp*(np.linalg.norm(ps)/chi-1)),.055,1.35))
            avg=genes+mean*spread
            report={}
            if it==1 or it%a.interval==0 or it==a.generations:
                choices=np.stack([avg,pop[idx[0]]])
                tests,v=get(pool,choices,valid);valid_steps+=v
                np.savez(root/f'check_{it}.npz',candidate=choices,results=tests)
                report['dev']=[summary(r) for r in tests]
                k=int(np.argmax(tests[:,:,0].mean(1)))
                if report['dev'][k]['score']>value:
                    best=choices[k].copy();value=report['dev'][k]['score']
                    np.save(root/'best.npy',best)
                print('dev',report['dev'][k],flush=True)
            rec=dict(iteration=it,steps=steps,valid_steps=valid_steps,best_dev=float(value),score=float(rank.mean()),sigma=sigma,elapsed=time.perf_counter()-wall,**report)
            with (root/'progress.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
            np.savez(root/'temp.npz',iteration=it,steps=steps,valid_steps=valid_steps,mean=mean,C=C,pc=pc,ps=ps,sigma=sigma,best=best,value=value,genes=genes,spread=spread,rng=json.dumps(rng.bit_generator.state))
            os.replace(root/'temp.npz',root/'state.npz')
            print('iteration',it,steps,round(value,5),round(sigma,3),round(rec['elapsed'],1),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('name')
    a.add_argument('--train',type=int,default=2101000)
    a.add_argument('--dev',type=int,default=2131000)
    a.add_argument('--seed',type=int,default=2100008)
    a.add_argument('--valid',type=int,default=8)
    a.add_argument('--pop',type=int,default=10)
    a.add_argument('--batch',type=int,default=3)
    a.add_argument('--generations',type=int,default=18)
    a.add_argument('--interval',type=int,default=5)
    a.add_argument('--sigma',type=float,default=.58)
    a.add_argument('--origin')
    train(a.parse_args())
