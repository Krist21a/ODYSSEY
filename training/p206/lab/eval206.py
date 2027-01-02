"""Recompute old, paired and extended holdouts independently. Run from training."""
from pathlib import Path
import types,sys,time,json,argparse,hashlib,zipfile
import numpy as np
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path.insert(0,str(T))
from p204.lab.replay204 import Visitor,force,mj,metrics,extend,movement,load_metrics
from concurrent.futures import ProcessPoolExecutor
from p203.lab.run203 import table,write,read
from p204.lab.phase204 import mocap
RUN=O.parent/'run'
TR=RUN/'traces'
SOURCES=[Path(__file__),T/'p205/lab/eval205.py']+[T/'p204/lab'/n for n in ('sole.py','phase204.py','replay204.py')]+[T/n for n in ('p202/lab/force.py','p202/lab/metrics.py','p203/lab/whole.py','p20/arm/audit.py','p116/cabinet.py')]
SCRIPTS={p.relative_to(T).as_posix():force.digest(p) for p in SOURCES}
VER=hashlib.sha256(json.dumps([mj.__version__,np.__version__,SCRIPTS],sort_keys=True).encode()).hexdigest()


from p205.lab.eval205 import audit as prior_audit

def audit(path,tag):
    x=prior_audit(path,tag)
    r=x['row'];c=x['scenario']
    r['request']=c.get('request',.448)
    r['right']=bool(c.get('right',False))
    if r.get('anchor_s') is not None:
        z=[e for e in x['events'] if e['off_s']>=r['anchor_s'] and e['on_s']<=(r['door_contact'] or r['duration'])]
        r['late_l']=sum(e['side']=='L' for e in z)
        r['late_r']=sum(e['side']=='R' for e in z)
        r['before_gate']=sum(e['off_s']<r['approach_done']+.60 for e in z)
        r['pre_gate_episode']=int(r['before_gate']>0)
        r['extra_lat_cm']=sum(abs(e['dy_cm']) for e in z)
    with np.load(path) as a:
        if r['operation_start'] is not None:
            point=a['qpos'][round(r['operation_start']/.02),:2]
            r['dx_cm'],r['dy_cm']=100*(point-np.array([c['dist'],c['side']]))
        if r.get('approach_done') is not None:
            t=a['time'];stop=r['approach_done']
            sel=(t>stop+.15)&(t<stop+.40)
            if sel.any():
                r['lateral_speed_early']=np.max(abs(a['qvel'][sel,1]))
                dcm=a['com'][sel,1]+.20*a['qvel'][sel,1]-a['feet'][sel,:,:,1].mean((1,2))
                r['lateral_dcm_early_cm']=100*np.max(abs(dcm))
    return x


def jobs(group):
    cfg=read(RUN/'protocol.json')
    assert cfg['test']==[2166100,2166199]
    return [(TR/f"{seed}_{tag}.npz",tag) for i,seed in enumerate(range(2166100,2166200))
            for tag in (['P205','plan','imit','P206'] if i<16 else ['P206'])
            if group=='holdout' or (i<16 and group=='paired') or (i<16 and tag==group)]


def replay_one(path,tag):
    dst=O/'cache'/(path.stem+'.json')
    sha=force.digest(path)
    if dst.is_file():
        x=read(dst)
        if x.get('ver')==VER and x['row']['source']==sha:return x
    x=audit(path,tag);x['ver']=VER
    assert x['row']['source']==sha and x['row']['seed']==int(path.stem.split('_')[0])
    import os
    tmp=dst.with_suffix('.'+str(os.getpid())+'.new')
    write(tmp,x);tmp.replace(dst)
    return x


def summarize(group,data):
    out=O/group;out.mkdir(exist_ok=True,parents=True)
    rows=[];events=[];phases=[];scenarios={};init={}
    for x in data:
        r=x['row'];i=r['seed'];c=x['scenario']
        # Controller variants may carry additional planning flags; compare the physical setup directly.
        fields=['seed','dist','side','mu','resistance','g','locked','mode','jitter']
        phys={k:c.get(k,True if k=='jitter' else None) for k in fields}
        assert scenarios.setdefault(i,phys)==phys and init.setdefault(i,r['initial_hash'])==r['initial_hash']
        rows.append(r)
        for key,dst in [('events',events),('phases',phases)]:
            dst.extend(dict(tag=r['tag'],seed=i,**z) for z in x[key])
    src=T/'p18/rawhuman/08_04.npz'
    write(out/'manifest.json',dict(mujoco=mj.__version__,numpy=np.__version__,scripts=SCRIPTS,
            recordings={r['path']:r['source'] for r in rows},cases=scenarios,cmu=force.digest(src),reference=mocap(src)))
    write(out/'trials.json',rows);table(out/'trials.csv',rows)
    table(out/'landings.csv',events);table(out/'rollover.csv',phases)
    print(group,len(rows),'verified',sum(r['verified_substeps'] for r in rows),'physics steps',flush=True)
    if (O/'report206.py').is_file():
        from p206.lab.report206 import report
        report(out,rows,mocap(src))


def run(group,wait=0):
    work=jobs(group);res={};start=time.monotonic()
    if not work:raise ValueError(group)
    with ProcessPoolExecutor(3) as pool:
        while len(res)<len(work):
            todo=[(path,tag) for path,tag in work if path not in res]
            ok=[(path,tag) for path,tag in todo if path.is_file() and zipfile.is_zipfile(path)]
            if not ok:
                if time.monotonic()-start>wait:raise FileNotFoundError(todo[0][0])
                time.sleep(4);continue
            for (path,_),x in zip(ok,pool.map(replay_one,*zip(*ok))):
                res[path]=x
                if len(res)%4==0 or len(res)==1:print(group,len(res),len(work),path.stem,'success',x['row']['success'],flush=True)
    summarize(group,[res[p] for p,_ in work])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('groups',nargs='*',default=['holdout'])
    ap.add_argument('--wait',type=int,default=0,help='max total seconds to wait for missing recordings')
    args=ap.parse_args()
    for group in args.groups:run(group,args.wait)
