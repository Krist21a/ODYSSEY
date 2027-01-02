"""Paired test suite plus a separate reprise of the previous flat-ground benchmark."""
from metrics18 import *
from suite18 import heldout_actions,heldout_walking
from actor18 import INIT,default
from concurrent.futures import ProcessPoolExecutor
import csv,argparse
METHODS=['p17e','initial','cut','actor18']
def perform(method,s,path=None):
    return rollout(s,'actor18' if method=='initial' else method,INIT if method=='initial' else None,path)
def experiment(job):
    group,s,method,walk=job
    r=perform(method,s)
    row=human_score(r,phase_test=walk)
    state=hashlib.sha256(r.q.tobytes()+r.u.tobytes()+r.ctrl.tobytes()).hexdigest()
    return dict(row,group=group,method=method,suite='walk' if walk else 'action',states=state)
def median(a,k):
    vals=[x[k] for x in a if x[k]!=None]
    return float(np.median(vals)) if len(vals) else None
def count(a):
    keys=['pose_deg','wrist_cm','arm_jerk','waist_jerk','switch_jerk','cmd_jerk','cmd_arm_jerk','stop_jitter','arm_accel',
          'arm_rate','control_rate','path_mean_cm','slip_mm','error_cm','yaw_deg','peak_deg','human_arm_corr',
          'human_leg_corr','human_trunk_corr','cadence','step_cm','joint_accel_rms','settle_s','arm_span_deg','elbow_span_deg']
    return dict(n=len(a),steps=sum(x['n'] for x in a),alive=sum(x['alive'] for x in a),
        precise=sum(x['precise'] for x in a),stopped=sum(x['stopped'] for x in a),
        pause_ok=sum(x['pause_ok'] for x in a),fine=sum(x['fine'] for x in a),switches=sum(x['switches'] for x in a),
        **{k:median(a,k) for k in keys})
def pairs(a,lhs,rhs,metrics):
    side={name:{x['seed']:x for x in a if x['method']==name and x['alive']} for name in (lhs,rhs)}
    common=sorted(set(side[lhs]).intersection(side[rhs]))
    d={'both_completed':len(common),'left':lhs,'right':rhs}
    rng=np.random.default_rng(4818)
    for k in metrics:
        m=np.array([[side[lhs][i][k],side[rhs][i][k]] for i in common if None not in (side[lhs][i][k],side[rhs][i][k])])
        if not m.size:continue
        delta=m[:,1]-m[:,0]
        ci=np.quantile(np.median(rng.choice(delta,(4000,len(delta))),axis=1),[.025,.975])
        d[k]=dict(n=len(m),median_l=float(np.median(m[:,0])),median_r=float(np.median(m[:,1])),
             median_delta=float(np.median(delta)),median_delta_ci95=ci.tolist(),lower_count=int((delta<0).sum()))
    return d
def write(rows):
    save(EVAL/'episodes.json',rows)
    with (EVAL/'episodes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
    report={}
    for task in ['action','walk']:
        pool=[x for x in rows if x['suite']==task]
        if not pool:continue
        cols='pose_deg wrist_cm arm_jerk waist_jerk switch_jerk arm_accel control_rate'.split() if task=='action' else 'human_arm_corr human_leg_corr human_trunk_corr arm_span_deg elbow_span_deg'.split()
        cols+=' cmd_arm_jerk cmd_jerk stop_jitter error_cm path_mean_cm slip_mm peak_deg'.split()
        by={}
        for name in dict.fromkeys(x['method'] for x in pool):
            rr=[x for x in pool if x['method']==name]
            by[name]={'overall':count(rr),'groups':{g:count([x for x in rr if x['group']==g]) for g in sorted(set(x['group'] for x in rr))}}
            if name!='actor18':by[name]['vs_new']=pairs(pool,name,'actor18',cols)
            print(task,name,'n / alive / precise / pose / jerk / slip',*[round(by[name]['overall'][k] or 0.,3) for k in ('n','alive','precise','pose_deg','cmd_jerk','slip_mm')])
        report[task]=by
    save(EVAL/'scores.json',report)
def evaluate(workers):
    choice=load(RUN/'selection/choice.json')
    assert digest(RUN/'chosen.npy')==choice['sha256']
    assert np.array_equal(default(),np.load(RUN/choice['name']/'best.npy'))
    trials=list(heldout_actions());old=list(heldout_walking())
    assert len(trials)==72 and len(old)==152 and len(set(x['seed'] for _,x in trials+old))==224
    save(EVAL/'scenarios.json',dict(action=trials,walk=old))
    batch=[(g,s,m,False) for g,s in trials for m in METHODS]+[(g,s,m,True) for g,s in old for m in ['p17e','actor18']]
    start=time.perf_counter()
    rows=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,r in enumerate(pool.map(experiment,batch)):
            rows.append(r)
            if (i+1)%48==0:print(i+1,'/',len(batch),round(time.perf_counter()-start,1),'s',flush=True)
            if i+1==len(trials)*len(METHODS):save(EVAL/'actions.json',rows)
    write(rows)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=10)
    evaluate(parser.parse_args().workers)
