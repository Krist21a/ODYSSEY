"""Temporal style PPO. Motor synergies are deterministic shifts downstream of Gaussian sampling."""
from motor208 import *
from p204.lab.sole import FootMeter
from ppo207 import init, optimize, critic
def trial(job):
    c,w,sigma,seed,horizon,styled,z=job;poses=[];active_mask=[]
    m,feet=plant();d=reset(m,feet,c);s=State(c);br=Brain(w)
    meter=FootMeter(m,feet,stride=10);q=d.qpos;u=d.qvel;rng=np.random.default_rng(seed)
    eps=rng.standard_normal((horizon,29));rows=[];lr=[.5,.5];last=ST;lastdelta=np.zeros(29)
    v=c['request'];mean=0.;peaks=0;lastswitch=0;old=0;cost=0.;t0=time.perf_counter()
    for i in range(horizon):
        x=s.sense(q,u,d.ctrl,i);da,dr=motor(s,x,i,q,z);f=br.features(x);mu,rate=br.predict(f);cc=critic(x,q,u,lr)
        a=mu+sigma*eps[i];ph=s.p+math.pi*s.r;s.tick(i,rate+dr)
        tick(m,d,a+da,s.r);slip,bw,toe,cop,L,H,_=meter.step(d);lr=[L,H]
        mean+=.17*(u[0]-mean)
        left=c['dist']-q[0];tar=0. if s.stop>=0 else v*smooth((i-24)/37)*(.32+.68*smooth((left-.04)/.39))
        tracking=math.exp(-22*(mean-tar)**2)
        sway=q[1]-c['side']*min(1.,q[0]/c['dist'])
        upright=math.exp(-54*tilt(q)**2-6*heading(q)**2-15*sway*sway)
        delta=d.ctrl-last;jerk=np.linalg.norm(delta-lastdelta);lastdelta=delta;last=d.ctrl.copy()
        power=abs(d.actuator_force*u[6:35]).sum()
        mode=1 if L>.15 and H<.08 else -1 if H>.15 and L<.08 else 0
        stutter=0.
        if mode and old!=mode:
            stutter=max(0.,.39-(i-lastswitch)*.02) if old else 0.
            lastswitch=i;old=mode
        active=tar>.15
        poses.append(q[7:36].copy());active_mask.append(active and i>70 and left>.62)
        # Weighted transfer between supports, forward roll on the loaded foot.
        motion=0.
        if active:
            reach=abs(d.geom_xpos[feet[0,0],0]-d.geom_xpos[feet[1,0],0])
            motion=.18*min(1.,reach/.235)+.09*max(0.,1.-abs(bw-1.)*3)
            if mode:motion+=.085*math.exp(-5.*(toe-min(1.,(i-lastswitch)/18.))**2)
            motion-=.18*max(0.,(rate+dr-.12)*20.)
        r=.32+.76*tracking+.6*upright+motion-.08*min(slip*12,2.)-.042*min(3.,max(0.,bw-1.35))-.00045*power-.17*min(jerk,1.)-1.1*stutter
        if active:r+=.18*min(1.,max(-1.,mean/v))-.19*(mode==0)
        if s.stop>=0:r+=.55*math.exp(-130*(left**2+sway**2)-12*abs(mean))-.20*(mode!=0)
        bad=fail(q);end=s.stop>=0 and i-s.stop>=105
        if left<.6:r-=.40*min(1.,abs(u[1])*4.)+.20*min(1.,abs(u[0]-tar)*5.)
        if bad:r-=24.
        if end and not bad:r+=10.*(math.hypot(left,q[1]-c['side'])<.06 and abs(heading(q))<.18 and tilt(q)<.15)
        rows.append((x,cc,a,mu,r))
        if bad or end:break
    nxt=critic(s.sense(q,u,d.ctrl,i+1),q,u,lr)
    assert not d.warning.number.any() and np.isfinite(q).all()
    batch=[np.asarray(b) for b in zip(*rows)]
    style_values=style().score(np.asarray(poses)) if styled else np.zeros(len(poses))
    batch[-1]+=2.25*style_values*np.array(active_mask)
    return batch,nxt,dict(style_avg=style_values[active_mask].mean() if any(active_mask) else 0.,seed=c['seed'],steps=i+1,x=q[0],y=q[1],fall=bad,stop=s.stop,end=end,seconds=time.perf_counter()-t0,request=v)

def policy(w):return {k:w[k] for k in ['W','B','bias','rate']}
def assess(job):
    c,w,z=job
    return sim((c,z,w,True))
def select(rows):
    from search208 import quality
    return np.mean([quality(r,.416,True)+r['ok'] for r in rows])
def stage(folder,rounds,seed=20751,style_on=True,n=12,start='match0',lr=.0000032):
    z=np.array(data(O/'init.json')['z']);root=O/folder;root.mkdir(exist_ok=True);ck=root/'latest.npz'
    rng=np.random.default_rng(seed)
    best=-100.;hist=[];first=0;it=0
    if ck.exists():
        w=dict(np.load(ck));meta=json.loads(str(w.pop('meta')));rng.bit_generator.state=meta['rng']
        first=meta['epoch'];it=meta['updates'];best=meta['best'];hist=data(root/'history.json')[:first]
        assert seed==meta['seed'] and style_on==meta['style']
    else:
        w=init(seed,load(start))
    init_time=time.perf_counter()
    with ProcessPoolExecutor(n) as ex:
        for epoch in range(first+1,rounds+1):
            now=time.perf_counter();sig=np.full(29,.009 if epoch<=12 else .006)
            sig[15:]=.024;sig[12:15]=.012;sig[[1,5,7,11]]*=.72
            p=policy(w);jobs=[]
            for j in range(n):
                i=21830000+(seed%100)*10000+epoch*32+j
                v=[.405,.405,.41,.405,.40,.415][j//2%6]
                c=case(i,v,float(rng.uniform(2.6,4.5)))
                jobs.append((c,p,sig,int(rng.integers(1,2**31)),850,style_on,z))
            rolls=list(ex.map(trial,jobs));elapsed=time.perf_counter()-now
            it,info=optimize(w,rolls,sig,it,rng,lr)
            ep=[b[-1] for b in rolls]
            row=dict(epoch=epoch,episodes=ep,rollout_s=elapsed,workers=n,worker_seconds=sum(a['seconds'] for a in ep),fall=sum(a['fall'] for a in ep),x_mean=np.mean([a['x'] for a in ep]),**info)
            if epoch%4==0 or epoch==1:
                dev=list(ex.map(assess,[(case(2182010+j,.405),policy(w),z) for j in range(12)]))
                row.update(dev=dev,score=select(dev))
                if row['score']>best:
                    best=row['score'];np.savez(root/'best.npz',**w,epoch=epoch)
            row['seconds']=time.perf_counter()-now;hist.append(row)
            put(root/'history.json',hist)
            meta=dict(z=z.tolist(),seed=seed,epoch=epoch,updates=it,best=best,rng=rng.bit_generator.state,style=style_on,lr=lr,workers=n,start=start)
            np.savez(root/'tmp.npz',**w,meta=json.dumps(meta));(root/'tmp.npz').replace(ck)
            if epoch==1 or epoch%4==0:np.savez(root/f'{epoch:03}.npz',**w,meta=json.dumps(meta))
            print(folder,epoch,it,row['samples'],round(row['x_mean'],2),row['fall'],round(row['kl'],4),round(row['weight_delta'],6),round(row.get('score',-1),2),round(row['seconds'],1),flush=True)
if __name__=='__main__':
    stage(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),bool(int(sys.argv[4])),int(sys.argv[5]),*sys.argv[6:])
