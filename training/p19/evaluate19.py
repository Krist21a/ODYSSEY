"""Full paired benchmark. The gait timing estimator uses measured contacts and FK, never the policy clock."""
from motion19 import *
from suite19 import tests
from metrics18 import human_score
import release19
from concurrent.futures import ProcessPoolExecutor
from human.g1_compare import measured_cycles
from human.gait_reference import cycle_fit
import csv
@lru_cache(maxsize=1)
def human_ref():
    return cycle_fit(('08_04',))[0]
def phase_stats(r):
    ix=(np.arange(r.n+1)>=r.s['a']+33)&(r.cmd[:r.n+1,0]>.10)
    try:obs,h=measured_cycles(environment('flat').model,r.q,50.,ix)
    except ValueError:return {}
    y=human_ref()
    values=dict(cycles=len(h['intervals']),stride_m=h['advance_per_step_m'],pelvis_pp_L=h['root_mid_y_pp_L'],
              stride_spm=h['step_rate_spm'],ankle_width_L=float(np.mean(obs['ankle_width_path_L'])))
    for label,key in [('lateral','root_mid_y_L'),('rotation','shoulder_hip_yaw_rad'),('knee','L_knee_rad'),
                      ('foot','L_foot_pitch_rad'),('swing','L_shoulder_swing_rad'),('support','left_anchor_proxy')]:
        f=obs[key]-np.mean(obs[key]);g=y[key]-np.mean(y[key])
        values[label+'_corr']=float((f@g)/max(1.e-9,np.linalg.norm(f)*np.linalg.norm(g)))
        values[label+'_rms']=float(np.sqrt(np.mean((f-g)**2)))
    return values
def hand_stats(r):
    j=np.arange(r.n+1)
    ix=np.flatnonzero((r.cues>0)&(j>=9)&(j<=r.n-9))
    out=dict(release_jerk=None,lag_ms=None,release_peak=None)
    if len(ix)>20:
        mse=[np.mean((r.q[ix+s,22:]-STAND[15:]-r.human[ix,3:])**2) for s in range(-9,10)]
        out['lag_ms']=int(20*(np.argmin(mse)-9))
    pos=np.flatnonzero((r.cues[:-1]!=0)&(r.cues[1:]==0))+1
    mask=np.zeros(r.n+1,bool)
    for t in pos:mask[t+1:t+36]=True
    if mask.any():
        jerk=np.diff(r.u[:,21:],n=2,axis=0)/(DT*DT)
        out['release_jerk']=float(np.sqrt(np.mean(jerk[mask[2:]]**2)))
        out['release_peak']=float(np.percentile(np.abs(r.u[mask,21:]),99.8))
    return out
def perform(name,s,path=None):
    if name not in ('p18','p19'):raise ValueError(name)
    r=rollout(s,'p18' if name=='p18' else release19.Controller,None,path)
    if path and name=='p19':
        # Keep the public file free of Python class/pickle payloads.
        with np.load(path,allow_pickle=False) as z:data={k:z[k] for k in z.files if k!='policy'}
        np.savez_compressed(path,policy=name,**data)
    return r
def fingerprint(r):
    return hashlib.sha256(r.q.tobytes()+r.u.tobytes()+r.ctrl.tobytes()).hexdigest()
def run(job):
    group,category,s,name=job;r=perform(name,s)
    return dict(human_score(r),**support(r),**hand_stats(r),**(phase_stats(r) if group=='level' else {}),
               family=name,suite=group,category=category,hash=fingerprint(r))
FIELDS='advance_cm cadence step_events width_cm period_s period_cv short_fraction com_transfer_cm hip_transfer_cm correct_side hip_amplitude_cm com_amplitude_cm body_osc_cm double_support heel_first toe_last heel_gap_mm toe_gap_mm mean_forward_mps speed_target speed_rmse support_knee_deg joint_accel_rms slip_mm peak_deg error_cm path_mean_cm yaw_deg settle_s pose_deg wrist_cm waist_deg arm_jerk switch_jerk cmd_jerk cmd_arm_jerk release_jerk lag_ms release_peak cycles stride_m pelvis_pp_L stride_spm ankle_width_L lateral_corr lateral_rms rotation_corr knee_corr foot_corr swing_corr support_corr'.split()
def compare(rows):
    a,b=[[x for x in rows if x['family']==name] for name in ('p18','p19')]
    seq=list(zip(a,b))
    assert len(a)==len(b) and all(x['seed']==y['seed'] for x,y in seq)
    def counts(l):
        return {k:int(sum(x[k] for x in l)) for k in ('alive','precise','stopped','fine','pause_ok','done','switches','n')}
    complete=[(x,y) for x,y in seq if x['alive'] and y['alive']]
    rng=np.random.default_rng(190211)
    metrics={}
    for field in FIELDS:
        val=np.array([[x[field],y[field]] for x,y in complete if x.get(field)!=None and y.get(field)!=None])
        if not len(val):continue
        first,second=np.median(val,axis=0)
        delta=val[:,1]-val[:,0]
        ci=np.percentile(np.median(rng.choice(delta,(3000,len(delta))),axis=1),[2.5,97.5])
        metrics[field]=dict(n=len(val),old=first,new=second,median_delta=np.median(delta),ci95=ci.tolist())
    up=sum(x['precise']<y['precise'] for x,y in seq)
    down=sum(x['precise']>y['precise'] for x,y in seq)
    return dict(n=len(seq),paired_alive=len(complete),old=counts(a),new=counts(b),gained=up,lost=down,paired=metrics)
def evaluate(workers):
    specs=list(tests())
    assert len(specs)==len({s['seed'] for _,_,s in specs})==288
    assert digest(RUN/'policy.npz')==load(RUN/'selection/choice.json')['sha256']
    save(EVAL/'specs.json',specs)
    jobs=[(g,t,s,k) for g,t,s in specs for k in ('p18','p19')]
    start=time.perf_counter();rows=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,x in enumerate(pool.map(run,jobs),1):
            rows.append(x)
            if i%48==0:print(i,round(time.perf_counter()-start,1),'seconds',flush=True)
    save(EVAL/'episodes.json',rows)
    with (EVAL/'episodes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
        w.writeheader();w.writerows(rows)
    refpath=TRAIN/'p18/run/eval/episodes.json'
    if refpath.is_file():
        base={x['seed']:x['states'] for x in load(refpath) if x['method']=='actor18'}
        old=[x for x in rows if x['family']=='p18' and x['suite'] in ('walk','action')]
        assert len(old)==len(base)==224 and all(base[x['seed']]==x['hash'] for x in old)
        print('Matched all 224 previous P1.8 trajectories.')
    report={}
    for group in ['level','chain','action','walk']:
        subset=[r for r in rows if r['suite']==group]
        stats=compare(subset)
        stats['groups']={k:compare([r for r in subset if r['category']==k]) for k in sorted({r['category'] for r in subset})}
        report[group]=stats
        print(group,'survival/precision',[(stats[k]['alive'],stats[k]['precise']) for k in ['old','new']],flush=True)
        print({f:[round(float(stats['paired'][f][k]),3) for k in ('old','new')] for f in ('advance_cm','cadence','com_transfer_cm','path_mean_cm','joint_accel_rms','switch_jerk') if f in stats['paired']})
    save(EVAL/'scores.json',report)
if __name__=='__main__':evaluate(int(sys.argv[1]) if len(sys.argv)>1 else 10)
