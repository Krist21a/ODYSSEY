from refit213 import *
from baseline213 import testset
def episode13(c,dest=None,mode='normal',prefix=None):
    wall=time.perf_counter();cpu=time.process_time()
    a=Trial13(c,prefix or pre13(c['seed'],c['gait']),gain=0. if mode=='no_tilt' else 1.05)
    t=time.perf_counter()
    scale={'noise':1.,'severe':2.}.get(mode,0.)
    eps=noisy(np.zeros((1900,24)),scale,np.random.default_rng(213810+c['seed'])) if scale else None
    swap=mode=='no_prediction'
    trigger=None;h=0;decision='reject';posterior=np.zeros(5)
    if not fall(a.d.qpos):
        for j in range(190):
            a.drive(1. if j<16 else .14)
            if j<69:continue
            y=np.asarray(a.raw)
            if scale:
                y=y+eps[:len(y)]
            k=onset(y)
            if k is not None and len(y)>=k+28:
                trigger=k;posterior=decide13(y,k)
                decision=ACTIONS[int(posterior.argmax())]
                if posterior[-1]>.52:decision='reject'
                if swap:decision='medium'
                break
            if fall(a.d.qpos):break
    first=a.i;ts=a.d.time;angle=a.mon.lever
    tripped=False;maxshift=max(abs(a.shift))
    if decision!='reject' and not fall(a.d.qpos):
        depth={'press':-.0015,'medium':.0035,'slow':.003,'deep':.0045}[decision]
        # Shorten follow-through for early contact. Bound the extra motion relative to onset.
        endpoint=a.release-1.-max(0.,(a.lever+33.-a.i)*1.18)
        while a.i+.78<endpoint:
            z=servo.slow((a.i-first)/max(1.,endpoint-first-5.))
            a.drive(.78,z*depth,'press')
            if fall(a.d.qpos):break
        for _ in range(2):a.drive(0.,depth,'hold')
    elif not fall(a.d.qpos):
        for _ in range(8):a.drive(-.75,0.,'unload')
    last=len(a.rows)-1
    if not fall(a.d.qpos):a.retreat(decision=='reject')
    r=a.score();budget=r['peak']<=20 and r['impulse']<=2.5
    r.update(method='P213',mode=mode,action=decision,prob=1.-posterior[4] if trigger is not None else 0.,
        decision_t=ts,first_t=a.t0,observed_onset=None if trigger is None else a.t0+trigger*.002,probe_angle=angle,
        posterior=posterior.tolist(),handoff=a.k*.02,entry=a.entry,stagger_error=float(np.linalg.norm(a.delta)),
        safe_success=bool(r['success'] and budget),safe=bool(not r['power'] and not r['fall'] and r['stable'] and r['clear'] and budget),
        no_contact=not r['contact'],events=a.mon.events,elapsed=time.perf_counter()-t,
        worker_seconds=time.perf_counter()-wall,cpu_seconds=time.process_time()-cpu,seed=c['seed'],condition=c['condition'],gait=c['gait'])
    if dest:
        q,v,u,phase,down,wrist,com,motor=map(np.asarray,zip(*a.rows));s=np.array(a.sub)
        u2=np.concatenate([u[:1],np.repeat(u[1:],10,axis=0)])
        first=round(a.t0/.02)+1
        for i in range(first,last+1):
            for k in range(10):u2[(i-1)*10+k+1]=u[i-1]+((k+1)/10)*(u[i]-u[i-1])
        assert len(u2)==len(s)
        np.savez_compressed(dest,qpos=q,qvel=v,ctrl=u,ctrl2=u2,phase=phase,time=.02*np.arange(len(q)),
             contact=down,wrists=wrist,com=com,actuator_force=motor,contacts2=s[:,:2],device2=s[:,2:4],
             power2=s[:,4:].astype(bool),time2=.002*np.arange(len(s)),scenario=json.dumps(c,default=serial),
             result=json.dumps(r,default=serial),decision_t=r['decision_t'],prob=r['prob'],action=r['action'],
             obs_time=a.t0+.002*np.arange(1,len(a.raw)+1),obs=a.raw,policy='P2.1.3 '+mode)
    return r
def dev(c):
    r=episode13(c)
    put(W13/'dev'/(id13(c)+'.json'),dict(case=c,result=r))
    return id13(c),r['action'],r['success'],r['fall'],round(r['peak'],2),round(float(r['impulse']),2),round(float(r['max_angle']),3)
def trial(c):
    p=W13/'test'/('new_'+id13(c)+'.json')
    if p.exists():return p.stem
    dest=W13/'film'/(id13(c)+'_P213.npz') if c['seed']==2533100 and c['condition'] in ('normal','locked','ood') else None
    r=episode13(c,dest)
    put(p,dict(case=c,result=r))
    return id13(c),r['action'],r['success'],r['contact'],r['fall'],round(r['peak'],2)
if __name__=='__main__':
    if 'test' in sys.argv:jobs13(trial,testset(),'test')
    else:jobs13(dev,[c for i,g in FAMILIES for c in vars13(i,g,'dev') if c['condition'] in ('normal','friction','locked','damping','ood')],'dev')
