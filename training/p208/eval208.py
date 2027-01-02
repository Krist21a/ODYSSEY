"""Cold starts only. No external force, playback or balance takeover."""
from motor208 import *
from p208.brake.brake208 import BrakeState
@lru_cache(None)
def brain(tag):return Brain(dict(np.load(O/(tag+'.npz'))))
def deterministic(c,tag,dest=None):
    br=brain(tag);z=br.w['synergy'];s=BrakeState({**c,'brake_mode':int(br.w['mode'])});m,feet=plant();d=reset(m,feet,c)
    q=d.qpos;u=d.qvel;floor=m.geom('floor').id
    tips=[m.body(n+'_wrist_yaw_link').id for n in ['left','right']]
    states=[];speed=[];ctrl=[];com=[];foot=[];contact=[];phase=[];lat=[];arm=[];torques=[];rates=[];input_log=[];means=[]
    def sample(stage):
        flags=np.zeros(m.ngeom,bool);gg=d.contact.geom
        flags[gg[gg[:,0]==floor,1]]=True;flags[gg[gg[:,1]==floor,0]]=True
        states.append(q.copy());speed.append(u.copy());ctrl.append(d.ctrl.copy());com.append(d.subtree_com[1].copy())
        foot.append(d.geom_xpos[feet].copy());contact.append(flags[feet]);phase.append(stage);arm.append(d.xpos[tips].copy());torques.append(d.actuator_force.copy())
    sample('init');begin=time.perf_counter()
    v=c['request'];N=round(50*(c['dist']/min(.34,v)+6))
    for i in range(N):
        t=time.perf_counter_ns()
        x=s.sense(q,u,d.ctrl,i);da,dr=motor(s,x,i,q,z);f=br.features(x);mu,rate=br.predict(f);mu+=da;rate+=dr;s.tick(i,rate)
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
      family=tag,flat=True,stage=phase[-1],assist=0.,source='style208',elapsed=time.perf_counter()-begin,hash=hashlib.sha256(a.tobytes()).hexdigest(),control_p99=np.percentile(lat,99),over20=sum(t>20 for t in lat))
    seg2=(times>1.7)&(times<(stop or times[-1])-1.35)
    idx=np.where(seg2)[0]
    down=ct.any(2);ft=np.array(foot).mean(2)
    hits=[(h,j) for h in idx for j in [0,1] if down[h,j] and not down[h-5:h,j].any()]
    gap=[ft[h,j,0]-ft[h,1-j,0] for h,j in hits];delta=np.diff([h for h,_ in hits])
    r.update(score_style=float(style().score(a[:,7:36])[seg2].mean()) if len(idx) else 0.,gap=np.median(gap) if gap else 0.,spm=3000/np.median(delta) if len(delta) else 0.,
      terminal_sway=np.ptp(np.array(com)[s.stop:,1]) if s.stop>=0 else .3,mode=int(br.w['mode']))
    if dest:
        dest.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dest,qpos=a,qvel=b,ctrl=ctrl,com=com,feet=foot,contact=ct,phase=phase,time=times,wrists=arm,actuator_force=torques,
            policy_ms=lat,clock=rates,inputs=np.array(input_log),means=means,assist=np.zeros(i+1),source=np.full(i+1,'style208'),scenario=json.dumps(c),
            result=json.dumps(r,default=lambda x:x.item()),policy=tag)
    return r

def task(arg):
    tag,c,record=arg
    dest=D8/'traces'/f"{c['seed']}_{tag}.npz" if record else None
    if dest and dest.exists():
        with np.load(dest) as z:
            assert json.loads(str(z['scenario']))==c and str(z['policy'])==tag
            return json.loads(str(z['result']))
    return deterministic(c,tag,dest)
def summary(a):
    return dict(n=len(a),success=sum(r['success'] for r in a),strict=sum(r['end_in_gate'] and r['stable'] for r in a),fall=sum(r['fall'] for r in a),**{k:np.median([r[k] for r in a]) for k in ('cruise','spm','gap','score_style','terminal_sway','position_error')})
def run(tag,cases,n,record=True):
    rows=[];out=O/f"{tag}_{cases[0]['seed']}.json"
    with ProcessPoolExecutor(n) as pool:
        for r in pool.map(task,[(tag,c,record) for c in cases]):
            rows.append(r);put(out,rows)
            if len(rows)%10==0 or len(rows)==len(cases):print(tag,summary(rows),flush=True)
def testset(group):
    if group=='short':return [case(i,.405,4. if i<2188010 else 8.) for i in range(2188000,2188020)]
    if group=='long':return [case(i,.405,20.) for i in range(2189000,2189100)]
    if group=='speeds':return [case(2188100+j*10+h,v,4.) for j,v in enumerate([.38,.426,.448,.50,.60,.80]) for h in range(8)]
    if group=='stop':return [case(2188200+j,.405,4. if j%4<2 else 8.) for j in range(80)]
    raise KeyError(group)
if __name__=='__main__':
    run(sys.argv[1],testset(sys.argv[2]),int(sys.argv[3]),True)
