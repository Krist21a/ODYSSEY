from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from model210 import *
DEPTH={'medium':.007,'slow':.009,'deep':.014}
def decide(root,method):
    t=time.perf_counter()
    a=root.fork()
    assist=method=='assisted'
    if method=='passive':
        a.inspect(31,.33);stage='passive'
    else:
        a.inspect(45,.2)
        early=predict('early',features(a),assist)
        # Fixed time budget. A likely blocked lever is unloaded by holding the
        # softly shaped approach instead of commanding the faster second segment.
        stage='fast' if method in ('active','assisted') and early[4]<.35 and early.max()<.94 else 'fixed'
        a.inspect(6,.40 if stage=='fast' else .20)
    obs=features(a)
    p=predict(stage,obs,assist)
    if method=='oracle':p=np.eye(5)[oracle(a.c)]
    action=ACTIONS[4 if p[4]>=.35 else np.argmax(p[:4])]
    meta=dict(method=method,stage=stage,prob=1.-p[4],action=action,probabilities=p.tolist(),
        decision_t=round(a.d.time,5),probe_start=round(a.start,4),probe_angle=max(x[3] for x in a.sub),
        probe_peak=a.mon.peak_l,history_size=len(obs))
    if method!='passive':
        meta.update(early_p=early.tolist(),choice_t=round(a.start+.9,4))
    assert not a.mon.power and meta['probe_angle']<.262
    return a,meta
def finish_trial(a,meta,dest=None):
    action=meta['action']
    a.guard=action!='reject'
    meta['tripped']=False
    try:
        if action in DEPTH:a.press(DEPTH[action])
        else:a.ramp(action)
    except Trip:
        meta['tripped']=True;a.ramp('reject')
    r=a.score()
    r.update(meta)
    r.update(arrival=True,cleared=r['clear'],opened=r['door'],lever_peak_N=r['peak'],impulse_l=r['impulse'],power_on=r['power_t'],
        seed=a.c['seed'],locked=a.c['locked'],safe=bool(r['stable'] and r['clear'] and not r['fall'] and not r['power'] and r['peak']<=20. and r['impulse']<=2.5),
        events=a.mon.events)
    if dest:
        dest=Path(dest);dest.parent.mkdir(exist_ok=True,parents=True)
        q,v,u,phase,down,wrist,com,motor=map(np.asarray,zip(*a.rows))
        s=np.array(a.sub)
        np.savez_compressed(dest,qpos=q,qvel=v,ctrl=u,phase=phase,time=.02*np.arange(len(q)),
            contact=down,wrists=wrist,com=com,actuator_force=motor,contacts2=s[:,:2],device2=s[:,2:4],
            power2=s[:,4:].astype(bool),time2=.002*np.arange(len(s)),scenario=json.dumps(a.c,default=serial),
            result=json.dumps(r,default=serial),decision_t=r['decision_t'],prob=r['prob'],action=action,
            obs_time=[z[0] for z in a.features],obs=features(a),policy='P2.1.0 '+meta['method'])
    return r
def run210(case,template_path,method='active',dest=None):
    root=Sim(case,template_path)
    return finish_trial(*decide(root,method),dest=dest)
def film(c):
    a=Sim(c,template(c['seed']))
    for method in ('active','passive'):
        r=finish_trial(*decide(a,method),dest=R/'film'/f"{c['condition']}_{method}.npz")
        print(c['condition'],method,r['action'],r['peak'],r['impulse'],r['success'],r['safe'],flush=True)
if __name__=='__main__':
    for c in cases('test'):
        if c['seed']!=2510300:break
        if c['condition'] in ('normal','tight','locked','ood'):film(c)
