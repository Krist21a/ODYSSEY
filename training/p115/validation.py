"""P1.15 paired MuJoCo evaluation. Shared commands, impulses and initial state. Compare at real time."""
from bench import *
from weight13.study import scene,phase,run as original
from walk import Controller as Pilot
from advance import Controller as Advance
from human115 import joint_signals,reference,aligned
from human.gait_reference import align,sm,symmetrize,clip,intervals
from human.g1_compare import from_g1,markers
from train_walk import write,D
import json,os
from types import SimpleNamespace
from policy113 import assess,no_push
RUN=D/'eval'
TAGS=['p113','transfer','p115','advance']
def factory(tag,g):
    if tag=='p113':return policy('p113',g.model,g.data)
    if tag=='transfer':return Base()
    if tag=='p115':return Pilot()
    if tag=='advance':return Advance()
    raise ValueError(tag)
def repeat(job):
    row=original(job)
    expected=load(T13.parent/'weight13/validation.json')['rows']
    ref=next(x for x in expected if x['seed']==row['seed'] and x['id']==row['id'])
    assert ref['hash']==row['hash']
    return row
def tilt_phase(x):
    y=x-x.mean();A=np.mean(y*np.exp(2j*np.pi*PHASE))
    return float(np.angle(A)/(2*np.pi)%1.),2.*abs(A)
def signs(x):
    keys={'root':'root_mid_y_L','pelvis':'hip_yaw_rad','trunk':'shoulder_hip_yaw_rad','arm':'L_shoulder_swing_rad','knee':'L_knee_rad'}
    out={}
    for k,s in keys.items():out[k+'_phase'],out[k+'_amplitude']=tilt_phase(x[s])
    out['root_pp_L']=np.ptp(x['root_mid_y_L']);out['ankle_width_L']=x['ankle_width_path_L'].mean()
    out['arm_leg_cycles']=(out['arm_phase']-tilt_phase(x['ankle_gap_x_L'])[0])%1.
    return out
def held():
    refs,meta=reference(['08_04'])
    z,d,info=clip('08_04');joint_signals(z,d)
    tib=intervals(z['extrema']);L=info['leg_m']
    h=np.stack([np.minimum(d[side+'_fore_height_L'],d[side+'_heel_height_L']) for side in ('L','R')],axis=1)
    meta['kinematic_signals']=signs(refs)
    meta['clearance_cm']=float(np.median([100*L*v for a,b,c in tib for v in h[a:c].max(0)]))
    meta['contact_note']='Estimated ankle/forefoot motion and virtual heel. No force plates.'
    return meta
def cases():
    h=held()
    count=0
    for group,v in [('slow',.22),('cruise',.345),('fast',.405),('brisk',.47),('turn_stop',.29),('push',.32),('human_speed',h['cycle_medians']['net_speed_mps']),('low_g',.22)]:
        for j in range(6 if group not in ('human_speed','low_g') else 3):
            seed=9581500+count;count+=1;rng=np.random.default_rng(seed)
            n=int(rng.integers(237,268)); mu=float(rng.uniform(.46,.765))
            parts=[(n,v,0.)];pulses=[]
            if group=='turn_stop':
                w=.21 if j%2 else -.21
                parts=[(103,.282,0.),(109,.265,w),(71,0.,0.),(96,.235,-w),(37,.151,0.)]
            if group=='push':
                direction=[90.,-95.,148.,-36.,15.,-141.][j]
                pulses=[(134+j*6,5.5+.65*j,direction)]
            s=motion(seed,parts,pulses,mu,25,104)
            if group=='low_g':s['g']=4.
            yield group,j,s
class Timed(CommandSource):
    def __init__(self,c,s):
        super().__init__(c,s);self.ms=[]
    def act(self,e,v,w,cue):
        start=time.perf_counter_ns();out=super().act(e,v,w,cue)
        self.ms.append((time.perf_counter_ns()-start)*1.e-6);return out
def gait(m,r,mask):
    d,L,w=from_g1(m,r.q)
    joint_signals(dict(world=w,yaw=r.t[:,3]),d)
    tris=markers(d['ankle_gap_x_L'],50.,mask)
    if len(tris)==0:return {}
    h=[align(d,tri) for tri in tris]
    avg={k:np.mean([x[k] for x in h],axis=0) for k in h[0]}
    out=signs(avg)
    goal,_=reference(['08_04'])
    rel=('root_mid_y_L','hip_yaw_rad','shoulder_hip_yaw_rad','L_shoulder_swing_rad','L_knee_rad','L_foot_pitch_rad')
    for k in rel:
        x=avg[k];y=goal[k]
        out['rmse_'+k]=np.sqrt(np.mean((x-y)**2))
        out['shape_'+k]=np.sqrt(np.mean(((x-x.mean())-(y-y.mean()))**2))
    step=[np.linalg.norm(r.q[c,:2]-r.q[a,:2])*.5 for a,b,c in tris]
    out['cycles']=len(tris);out['leg_m']=L
    out['step_cm_cycle']=np.median(step)*100;out['step_L']=np.median(step)/L
    out['spm']=np.median([6000./(c-a) for a,b,c in tris])
    out['speed_cycle_mps']=np.median([100.*dist/(c-a) for (a,b,c),dist in zip(tris,step)])
    out['clearance_cm']=np.median([100.*v for a,b,c in tris for v in r.low[a:c].max(0)])
    return out
def eval1(job):
    tag,group,j,s=job
    with ground(s) as g:
        c=factory(tag,g);driver=Timed(c,s)
        r=rollout(s,Factory(driver))
        row=summarize(r)
        row.update(tag=tag,group=group,id=j,hash=fingerprint(r),command=s['v'],g=s['g'],mu=s['mu'],cycles=0)
        ms=np.array(driver.ms);row.update(p99_ms=np.percentile(ms,99),max_ms=ms.max(),overtime=int((ms>20.).sum()))
        row['steps']=len(ms)
        t=r.t;mask=(np.arange(r.n+1)>=s['a']+33)&(r.cmd[:r.n+1,0]>.1)
        if not r.fall and int(mask.sum())>=52:
            dx=np.diff(t[:,:2],axis=0)
            tangent=np.column_stack((np.cos(r.ref[:-1,2]),np.sin(r.ref[:-1,2])))
            forward=(dx*tangent).sum(1)[mask[1:]]
            distance=forward.sum()
            row.update(double_support=r.ct[mask].all(1).mean(),distance_m=distance,
                speed_mps=50*forward.mean(),speed_bias_mps=50*forward.mean()-r.cmd[:r.n+1][mask,0].mean(),
                slip_mm_m=1000*t[mask,9].sum()/max(.05,distance),
                jerk_rad_s3=np.sqrt((np.diff(sm(r.q[:,7:],50.,.04),n=3,axis=0)[mask[3:]]**2).mean())*50**3,
                com_pp_cm=np.ptp(r.com[mask,2])*100)
            row.update(gait(g.model,r,mask))
        if j==0 or r.fall or (not row['precise'] and j==1):
            path=RUN/'traces'/f"{s['seed']}_{tag}.npz"
            np.savez_compressed(path,policy=tag,scenario=encode(s),time=np.arange(r.n+1)*.02,qpos=r.q,qvel=r.u,ctrl=r.ctrl,contact=r.ct,load_proxy_low=r.low,feet=r.ft,com=r.com,push=r.force[:r.n+1],track=r.t,cmd=r.cmd[:r.n+1],timing=r.timing,angles=r.phase,reason=row['reason'],terminated=r.fall,act_ms=ms)
            row['trace']=path.name
    if s['pulses']:
        with ground(no_push(s)) as g:
            twin=rollout(no_push(s),Factory(CommandSource(factory(tag,g),no_push(s))))
        u=assess(r,twin)
        for k in ['step_adjusted','step_delay_s','recovery_s','step_resumed','step_kind','step_foot']:row[k]=u.get(k)
        row['twin_hash']=fingerprint(twin)
    return row
def run(nworker):
    verify();RUN.mkdir(exist_ok=True);(RUN/'traces').mkdir(exist_ok=True)
    dev=[(seed,idx,None if idx==0 else load(T13.parent/'weight13/choice.json')['params']) for idx in (0,1) for seed in range(9760000,9760012)]
    with ProcessPoolExecutor(nworker) as pool:
        t=time.perf_counter()
        rep=list(pool.map(repeat,dev))
        write(RUN/'baseline.json',rep)
        print('Reproduced',len(rep),'original trajectories',round(time.perf_counter()-t,2),flush=True)
        names=['frozen.npz','teacher.npz','advance_winner.npz','../walk.py','../pace.py','../advance.py']
        s=list(cases());write(RUN/'specs.json',s);write(RUN/'heldout.json',held())
        write(RUN/'lock.json',{k:digest(D/k) for k in names}|{'specs':digest(RUN/'specs.json')})
        jobs=[(tag,*row) for row in s for tag in TAGS]
        allrows=[]
        for row in pool.map(eval1,jobs):
            allrows.append(row)
            if len(allrows)%len(TAGS)==0:
                write(RUN/'episodes.json',allrows)
                print(len(allrows),row['group'],row['seed'],round(time.perf_counter()-t,1),[a['reason'] for a in allrows[-4:]],flush=True)
        print('Done',len(allrows),sum(v['n'] for v in allrows))
if __name__=='__main__':run(int(sys.argv[1]))
