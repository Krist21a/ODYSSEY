"""Mirrored diagonal cross-entropy search in full, unmodified G1 dynamics. Train -> dev -> locked holdout."""
from bench import *
from advance import Controller,ORIGIN,ITSCALE as SCALE115,LO as LO115,HI as HI115
import math,os,json
from functools import lru_cache
from weight13.study import phase
D=DIR115/'run'
@lru_cache(maxsize=1)
def teacher():
    with np.load(D/'teacher.npz') as z:return dict(z)
def loss(w,t,d):
    goal=teacher()
    def err(k,s=1.):return float(np.sqrt(np.mean((w[k]-s*goal[k])**2)))
    def ctr(k,s):
        x=w[k];y=s*goal[k]
        return float(np.sqrt(np.mean(((x-x.mean())-(y-y.mean()))**2)))
    sep=t['advance_per_step_L'];ratio=min(1.,sep/.88)
    return (16*err('root_mid_y_L')+6*err('ankle_width_path_L')+4*ctr('hip_yaw_rad',.72)+
            3*ctr('shoulder_hip_yaw_rad',.66)+2.1*ctr('L_shoulder_swing_rad',.85)+
            1.6*ctr('L_knee_rad',.54)+1.5*ctr('L_foot_pitch_rad',.14)+
            1.4*ctr('ankle_gap_x_L',ratio)+1.2*abs(d-.155)+.047*abs(t['step_rate_spm']-88.))
def trainrow(job):
    index,p,seed,v,mu,n=job
    s=motion(seed,[(n,v,0.)],mu=mu,start=25,stop=96)
    with ground(s) as g:
        c=Controller(p)
        r=rollout(s,Factory(CommandSource(c,s)));m=summarize(r)
        rec=dict(index=index,seed=seed,speed=v,mu=mu,active=n,n=r.n,alive=m['alive'],precise=m['precise'],reason=m['reason'],error=m['error_cm'],angle=m['peak_deg'],slip=m['slip_mm'],score=57.-r.n/s['n'])
        mask=(np.arange(r.n+1)>=s['a']+28)&(r.cmd[:r.n+1,0]>.1)
        if r.fall:return rec
        try:w,t=measured_cycles(g.model,r.q,50.,mask)
        except ValueError:return rec
        avg=t['net_speed_mps'];ds=r.ct[mask].all(axis=1).mean()
        fit=loss(w,t,ds)
        jig=float(np.sqrt(np.mean(np.diff(r.ctrl[mask],n=2,axis=0)**2)))
        pen=(2.8*(not m['precise'])+1.5*(not m['done'])+.13*min(15,m['error_cm'])+.12*max(0.,m['peak_deg']-8.)+
            .009*m['slip_mm']+.046*m['path_mean_cm']+8.5*abs(avg-v)+25.*jig)
        rec.update(score=fit+pen,tracking=fit,speed_mps=avg,cadence=t['step_rate_spm'],step=t['advance_per_step_m'],
            double=ds,width=w['ankle_width_path_L'].mean(),phase=phase(w['root_mid_y_L']),amp=np.ptp(w['root_mid_y_L']),jig=jig)
    return rec
def write(path,x):
    t=path.with_suffix('.part');t.write_text(encode(x),encoding='utf8');os.replace(t,path)
def atomic(name,**kw):
    d=D/(name+'_next.npz')
    np.savez_compressed(d,**kw);os.replace(d,D/(name+'.npz'))
def resume(run,epochs,nworker):
    root=D/(run+'.npz');seed=115630
    mu=ORIGIN.copy()
    sigma=.70*SCALE115;epoch=0;count=acc=0;leaders=[];history=[]
    if root.exists():
        z=np.load(root);epoch=int(z['epoch']);mu=z['mu'];sigma=z['sigma'];count=int(z['steps']);acc=int(z['episodes'])
        leaders=z['leaders'].tolist();history=load(D/(run+'.json'))[:epoch]
    start=time.perf_counter()
    with ProcessPoolExecutor(nworker) as pool:
        for it in range(epoch,epochs):
            rng=np.random.default_rng(seed+it)
            eps=rng.standard_normal((6,len(mu)))
            options=np.clip(np.vstack([mu,mu+sigma*eps,mu-sigma*eps]),LO115,HI115)
            cases=[(9331100+3*it+j,v,float(rng.uniform(.48,.72)),int(rng.integers(165,202))) for j,v in enumerate([.22 if it%2==0 else .345,.412 if it%2==0 else .45,.47 if it%2==0 else .50])]
            jobs=[(j,p,*s) for j,p in enumerate(options) for s in cases]
            rows=list(pool.map(trainrow,jobs))
            scores=np.array([r['score'] for r in rows]).reshape(len(options),-1)
            loss=.86*scores.mean(1)+.14*scores.max(1)
            elite=np.argsort(loss)[:4]
            opt=options[elite]
            mu=.22*mu+.78*np.average(opt,axis=0,weights=[.43,.29,.19,.09])
            sigma=np.maximum(.23*SCALE115,.71*sigma+.29*opt.std(axis=0))
            leaders.append(opt[0].tolist());count+=sum(r['n'] for r in rows);acc+=len(rows)
            history.append(dict(epoch=it+1,options=options,rows=rows,elite=elite,mu=mu,sigma=sigma))
            write(D/(run+'.json'),history)
            atomic(run,epoch=it+1,mu=mu,sigma=sigma,steps=count,episodes=acc,leaders=np.array(leaders),seed=seed,teacher=digest(D/'teacher.npz'))
            print('update',it+1,round(time.perf_counter()-start,1),count,round(loss.min(),3),int(sum(r['precise'] for r in rows)),[(a['speed'],round(a.get('step',0),3),int(a.get('cadence',0))) for a in rows if a['index']==elite[0]],flush=True)
        z=np.load(root)
        candidates=[*z['leaders'],z['mu']]
        dev=[(.26,.59,209),(.35,.51,224),(.405,.69,209),(.42,.57,215),(.22,.54,215),(.455,.70,234),(.47,.55,229),(.5,.60,233)]
        rows=list(pool.map(trainrow,[(j,p,9336600+k,*s) for j,p in enumerate(candidates) for k,s in enumerate(dev)]))
        scores=np.array([r['score'] for r in rows]).reshape(len(candidates),-1)
        total=.7*scores.mean(1)+.3*scores.max(1);idx=int(np.argmin(total))
        write(D/(run+'_dev.json'),dict(rows=rows,candidates=candidates,loss=total,choice=idx))
        atomic(run+'_winner',params=candidates[idx],steps=count,episodes=acc,epoch=epochs,selection=idx,teacher=digest(D/'teacher.npz'))
        print('DEV',idx,total,[r for r in rows if r['index']==idx],flush=True)
if __name__=='__main__':resume(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
