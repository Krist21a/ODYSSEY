"""Full-vector Gaussian PPO. Rollouts keep one policy version for each complete episode."""
from core207 import *
from p204.lab.sole import FootMeter
from functools import lru_cache
@lru_cache(None)
def plant():return world()
def critic(x,q,u,lr):
    return np.concatenate([x[:46],u[:3]*2.,np.array([q[2]*5-3.9,*lr])]).clip(-4,4)
def trial(job):
    c,w,sigma,seed,horizon,style=job
    m,feet=plant();d=reset(m,feet,c);s=State(c);br=Brain(w)
    meter=FootMeter(m,feet,stride=10);q=d.qpos;u=d.qvel;rng=np.random.default_rng(seed)
    eps=rng.standard_normal((horizon,30));rows=[];lr=[.5,.5];last=ST;lastdelta=np.zeros(29)
    v=c['request'];mean=0.;peaks=0;lastswitch=0;old=0;cost=0.;t0=time.perf_counter()
    for i in range(horizon):
        x=s.sense(q,u,d.ctrl,i);f=br.features(x);mu=f@w['B'];cc=critic(x,q,u,lr)
        a=mu+sigma*eps[i];ph=s.p+math.pi*s.r;s.tick(i,.1*a[29])
        tick(m,d,a[:29],s.r);slip,bw,toe,cop,L,H,_=meter.step(d);lr=[L,H]
        mean+=.17*(u[0]-mean)
        left=c['dist']-q[0];tar=0. if s.stop>=0 else v*smooth((i-24)/37)*(.32+.68*smooth((left-.04)/.39))
        tracking=math.exp(-22*(mean-tar)**2)
        sway=q[1]-c['side']*min(1.,q[0]/c['dist'])
        upright=math.exp(-54*tilt(q)**2-6*heading(q)**2-15*sway*sway)
        delta=d.ctrl-last;jerk=np.linalg.norm(delta-lastdelta);lastdelta=delta;last=d.ctrl.copy()
        power=abs(d.actuator_force*u[6:35]).sum()
        mode=1 if L>.15 and H<.08 else -1 if H>.15 and L<.08 else 0
        stutter=0.;stepbonus=0.
        if mode and old!=mode:
            stutter=max(0.,.39-(i-lastswitch)*.02) if old else 0.
            gap=abs(d.geom_xpos[feet[0],0].mean()-d.geom_xpos[feet[1],0].mean())
            if old and tar>.25:
                stepbonus=1.85*math.exp(-((gap-.245)/.056)**2)-2.7*max(0.,(.47-(i-lastswitch)*.02)*5.)
            lastswitch=i;old=mode
        active=tar>.15
        motion=0.
        if active and style is not None:
            j=int((ph/(2*math.pi)+.78)*len(style))%len(style)
            target=style[j];err=(q[7:36]-target[:29])/SC
            hand=(q[22]-q[29])-(target[15]-target[22])
            motion=.31*math.exp(-.62*min(12.,err@err/29.)-2*hand*hand)+.10*(1.-min(1.,abs(L-target[29])+abs(H-target[30])))
        r=.32+.76*tracking+.6*upright+motion-.08*min(slip*12,2.)-.042*min(3.,max(0.,bw-1.35))-.00045*power-.17*min(jerk,1.)-1.1*stutter
        r+=stepbonus-.09*max(0.,(a[29]-1.22))*float(active)
        if active:r+=.18*min(1.,max(-1.,mean/v))-.19*(mode==0)
        if s.stop>=0:r+=.55*math.exp(-130*(left**2+sway**2)-12*abs(mean))-.20*(mode!=0)
        bad=fail(q);end=s.stop>=0 and i-s.stop>=105
        if bad:r-=24.
        if end and not bad:r+=10.*(math.hypot(left,q[1]-c['side'])<.06 and abs(heading(q))<.18 and tilt(q)<.15)
        rows.append((x,cc,a,mu,r))
        if bad or end:break
    nxt=critic(s.sense(q,u,d.ctrl,i+1),q,u,lr)
    assert not d.warning.number.any() and np.isfinite(q).all()
    return [np.asarray(b) for b in zip(*rows)],nxt,dict(seed=c['seed'],steps=i+1,x=q[0],y=q[1],fall=bad,stop=s.stop,end=end,seconds=time.perf_counter()-t0,request=v)
def init(seed,w):
    rng=np.random.default_rng(seed)
    return {**w,'B':np.c_[w['B'],w['rate']*10.],'C':rng.normal(0,.17,(52,64)),'cb':np.zeros(64),'V':rng.normal(0,.01,64),'vb':np.zeros(1)}
def values(w,x):
    h=np.tanh(x@w['C']+w['cb']);return h@w['V']+w['vb'],h
def gae(rew,val,bootstrap,terminal,gamma=.99,lam=.95):
    nxt=0. if terminal else bootstrap
    delta=rew+gamma*np.r_[val[1:],nxt]-val
    a=0.;g=np.empty_like(delta)
    for i in range(len(g)-1,-1,-1):
        a=delta[i]+gamma*lam*a;g[i]=a
    return g
def logp(action,mu,sig):return -.5*(((action-mu)/sig)**2).sum(1)-np.log(sig).sum()-len(sig)*.5*np.log(2*math.pi)
def lossgrad(w,x,a,old,adv,sig):
    h=np.tanh(x@w['W']+w['bias']);f=np.concatenate((x,h),1);mu=f@w['B']
    ll=logp(a,mu,sig);ratio=np.exp(np.clip(ll-old,-12.,12.))
    gain=np.minimum(ratio*adv,np.clip(ratio,.8,1.2)*adv)
    permitted=np.where(adv>=0,ratio<=1.2,ratio>=.8)
    dmu=-(adv*ratio*permitted/len(x))[:,None]*(a-mu)/sig**2
    dh=(dmu@w['B'][x.shape[1]:].T)*(1-h*h)
    return -gain.mean(),dict(B=f.T@dmu,W=x.T@dh,bias=dh.sum(0)),float(np.mean((ratio-1.)-(ll-old))),float(np.mean(abs(ratio-1.)>.2))
def adam(w,grad,it,lr):
    norm=math.sqrt(sum(float(np.sum(g*g)) for g in grad.values()))
    for k,g in grad.items():
        g=g*min(1.,.75/(norm+1.e-12))
        m=w.setdefault('m_'+k,np.zeros_like(g));v=w.setdefault('v_'+k,np.zeros_like(g))
        m*=.9;m+=.1*g;v*=.999;v+=.001*g*g
        w[k]-=lr*(.25 if k in ['W','bias'] else 1.)*m/(1-.9**it)/(np.sqrt(v/(1-.999**it))+1.e-8)
    return norm
def check(w,x,a,lp,adv,sig):
    args=(x[:93],a[:93],lp[:93],adv[:93],sig);loss,g,_,_=lossgrad(w,*args)
    error={}
    for k in ['B','W','bias']:
        idx=np.unravel_index(np.argmax(abs(g[k])),g[k].shape);old=w[k][idx];h=1.e-7
        w[k][idx]=old+h;plus=lossgrad(w,*args)[0];w[k][idx]=old-h;minus=lossgrad(w,*args)[0];w[k][idx]=old
        error[k]=abs((plus-minus)/(2*h)-g[k][idx]);assert error[k]<1.e-4
    assert gae(np.ones(1),np.zeros(1),3,True)[0]==1 and np.isclose(gae(np.ones(1),np.zeros(1),3,False)[0],3.97)
    return error
def optimize(w,batches,sig,it,rng,lr):
    sets=[]
    for (x,c,a,mu,r),nxt,row in batches:
        val=values(w,c)[0]*100.;b=values(w,nxt)[0].item()*100.
        adv=gae(r,val,b,row['fall'] or row['end'])
        sets.append((x,c,a,mu,r,adv,(adv+val)/100))
    x,c,a,mu,r,adv,target=[np.concatenate(v) for v in zip(*sets)]
    adv=(adv-adv.mean())/(adv.std()+1.e-8);lp=logp(a,mu,sig)
    now=Brain(w).features(x)@w['B'];diff=float(np.max(abs(lp-logp(a,now,sig))))
    assert diff<1.e-6
    checks=check(w,x,a,lp,adv,sig) if it==0 else None
    start=it;old=w['B'].copy();kls=[];L=[];C=[];grad=[];cf=[]
    for epoch in range(4):
        idx=rng.permutation(len(x))
        for j in range(0,len(x),768):
            ids=idx[j:j+768]
            if len(ids)<64:continue
            loss,g,kl,frac=lossgrad(w,x[ids],a[ids],lp[ids],adv[ids],sig)
            if kl>.028:break
            it+=1;grad.append(adam(w,g,it,lr));kls.append(kl);L.append(loss);cf.append(frac)
            y=c[ids];v,h=values(w,y);dv=(v-target[ids])/len(y);dh=dv[:,None]*w['V']*(1.-h*h)
            adam(w,dict(C=y.T@dh,cb=dh.sum(0),V=h.T@dv,vb=dv.sum(keepdims=True)),it,.002)
            C.append(np.mean((v-target[ids])**2))
        if kl>.028:break
    info=dict(samples=len(x),reward=r.mean(),logprob_error=diff,gradcheck=checks,weight_delta=np.linalg.norm(old-w['B']),updates=it-start,total_updates=it,policy_loss=np.mean(L),value_mse=np.mean(C),kl=np.mean(kls),clipfrac=np.mean(cf),entropy=np.sum(np.log(sig)+.5*np.log(2*math.pi*math.e)),gradnorm=np.mean(grad))
    assert info['weight_delta']>0 and np.isfinite(info['kl'])
    return it,info
