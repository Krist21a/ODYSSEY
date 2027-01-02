"""Cold start deterministic evaluation. All locomotion comes from the selected actor."""
from core207 import *
from functools import lru_cache
@lru_cache(None)
def plant():return world()
@lru_cache(None)
def brain(tag):return Brain(load(tag))
def deterministic(c,tag,dest=None):
    br=brain(tag);s=State(c);m,feet=plant();d=reset(m,feet,c)
    q=d.qpos;u=d.qvel;floor=m.geom('floor').id
    tips=[m.body(n+'_wrist_yaw_link').id for n in ['left','right']]
    states=[];speed=[];ctrl=[];com=[];foot=[];contact=[];phase=[];lat=[];arm=[];motor=[];rates=[];input_log=[];means=[]
    def sample(stage):
        flags=np.zeros(m.ngeom,bool);gg=d.contact.geom
        flags[gg[gg[:,0]==floor,1]]=True;flags[gg[gg[:,1]==floor,0]]=True
        states.append(q.copy());speed.append(u.copy());ctrl.append(d.ctrl.copy());com.append(d.subtree_com[1].copy())
        foot.append(d.geom_xpos[feet].copy());contact.append(flags[feet]);phase.append(stage);arm.append(d.xpos[tips].copy());motor.append(d.actuator_force.copy())
    sample('init');begin=time.perf_counter()
    v=c['request'];N=round(50*(c['dist']/min(.34,v)+6))
    for i in range(N):
        t=time.perf_counter_ns()
        x=s.sense(q,u,d.ctrl,i);f=br.features(x);mu,rate=br.predict(f);s.tick(i,rate)
        cmd=ST+mu*SC
        if s.r:cmd=mirror(cmd)
        d.ctrl[:]=np.clip(cmd,*m.actuator_ctrlrange.T)
        lat.append((time.perf_counter_ns()-t)*1e-6)
        mj.mj_step(m,d,nstep=10);mj.mj_fwdPosition(m,d)
        stage='settle' if s.stop>=0 else 'brake' if c['dist']-q[0]<.47 else 'approach'
        sample(stage);rates.append([s.p,rate]);input_log.append(x);means.append(mu)
        if fail(q) or (s.stop>=0 and i-s.stop>=105):break
    assert not d.warning.number.any() and not d.xfrc_applied.any() and not d.qfrc_applied.any()
    assert not any(k.split('.')[0] in ('p203','p204','p205','p206','control206','locomotion203','control205','control204') for k in sys.modules)
    a=np.array(states);b=np.array(speed);ct=np.array(contact)
    times=np.arange(len(a))*.02
    dist=np.linalg.norm(a[:,:2]-[c['dist'],c['side']],axis=1);vel=np.linalg.norm(b[:,:2],axis=1)
    incl=np.array(list(map(tilt,a)));hdg=np.array(list(map(heading,a)))
    stable=bool(not fail(q) and len(a)>50 and np.max(incl[-50:])<.15 and ct[-50:].any(2).all(1).mean()>=.96 and np.max(vel[-50:])<.085)
    ok=(dist<.06)&(np.abs(hdg)<.18)&(incl<.15)&(vel<.10)
    arrival=bool(s.stop>=0 and ok[s.stop:].any())
    stop=s.stop*.02 if s.stop>=0 else None
    seg=(times>1.)&(times<(stop or times[-1])-.75)
    cruise=np.ptp(a[seg,0])/np.ptp(times[seg]) if seg.sum()>1 else 0.
    r=dict(seed=c['seed'],steps=i+1,success=arrival and stable,arrival=arrival,stable=stable,position_error=float(dist[-1]),end_in_gate=bool(ok[-1]),fall=fail(q),approach_done=stop,duration=times[-1],travel=q[0],max_x=a[:,0].max(),cruise=cruise,request=v,
      family=tag,flat=True,stage=phase[-1],assist=0.,source='neural29',elapsed=time.perf_counter()-begin,hash=hashlib.sha256(a.tobytes()).hexdigest(),control_p99=np.percentile(lat,99),over20=sum(t>20 for t in lat))
    if dest:
        dest.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dest,qpos=a,qvel=b,ctrl=ctrl,com=com,feet=foot,contact=ct,phase=phase,time=times,wrists=arm,actuator_force=motor,
            policy_ms=lat,clock=rates,inputs=np.array(input_log),means=means,assist=np.zeros(i+1),source=np.full(i+1,'neural29'),scenario=json.dumps(c),
            result=json.dumps(r,default=lambda x:x.item()),policy=tag)
    return r
def task(arg):
    c,name,tag=arg;path=D/'traces'/f"{c['seed']}_{name}.npz"
    if path.exists():
        a=np.load(path);assert str(a['policy'])==tag;return json.loads(str(a['result']))
    return deterministic(c,tag,path)
def run(tag,name,cases,n=5):
    rows=[]
    with ProcessPoolExecutor(n) as ex:
        for r in ex.map(task,[(c,name,tag) for c in cases]):
            rows.append(r);put(R/f'{name}_{cases[0]["seed"]}.json',rows)
            if len(rows)%8==0:print(name,len(rows),sum(z['success'] for z in rows),sum(z['fall'] for z in rows),flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],data(R/'baseline_cases.json'),int(sys.argv[3]))
