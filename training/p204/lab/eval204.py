"""Recompute old, paired and extended holdouts independently. Run from training."""
from pathlib import Path
import sys,time,json,argparse,hashlib,zipfile
import numpy as np
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path.insert(0,str(T))
from p204.lab.replay204 import audit,force,mj
from p203.lab.run203 import table,write,read
from p204.lab.phase204 import mocap
RUN=O.parent/'run'
TR=RUN/'traces'
SOURCES=[O/n for n in ('sole.py','phase204.py','replay204.py')]+[T/n for n in ('p202/lab/force.py','p202/lab/metrics.py','p203/lab/whole.py','p20/arm/audit.py','p116/cabinet.py')]
SCRIPTS={p.relative_to(T).as_posix():force.digest(p) for p in SOURCES}
VER=hashlib.sha256(json.dumps([mj.__version__,np.__version__,SCRIPTS],sort_keys=True).encode()).hexdigest()


def jobs(group):
    if group=='legacy':return [(T/f'p203/run/test/traces/{i}_P203.npz','P203') for i in range(2108300,2108316)]
    if group=='diagnostic':return [(T/'p203/run/test/traces/2108311_P203.npz','P203'),(T/'p203/run/corridor/2112302_P203.npz','P203')]
    cfg=read(RUN/'protocol.json')
    if group=='rediagnose':return jobs('diagnostic')+[(RUN/'diagnostic'/f"{i}_P204.npz",'P204') for i in (2108311,2112302)]
    if group=='extended':return [(RUN/'extended'/f"{c['seed']}_P204.npz",'P204') for c in cfg['extended']]
    return [(TR/f"{c['seed']}_{tag}.npz",tag) for i,c in enumerate(cfg['test'])
            for tag in (cfg['ablation'] if i<cfg['paired'] else ['P204'])
            if group=='holdout' or (i<cfg['paired'] and group=='paired') or (i<cfg['paired'] and tag==group)]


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
        assert scenarios.setdefault(i,c)==c and init.setdefault(i,r['initial_hash'])==r['initial_hash']
        rows.append(r)
        for key,dst in [('events',events),('phases',phases)]:
            dst.extend(dict(tag=r['tag'],seed=i,**z) for z in x[key])
    src=T/'p18/rawhuman/08_04.npz'
    write(out/'manifest.json',dict(mujoco=mj.__version__,numpy=np.__version__,scripts=SCRIPTS,
            recordings={r['path']:r['source'] for r in rows},cases=scenarios,cmu=force.digest(src),reference=mocap(src)))
    write(out/'trials.json',rows);table(out/'trials.csv',rows)
    table(out/'landings.csv',events);table(out/'rollover.csv',phases)
    print(group,len(rows),'verified',sum(r['verified_substeps'] for r in rows),'physics steps',flush=True)
    if (O/'report204.py').is_file():
        from p204.lab.report204 import report
        report(out,rows,mocap(src))


def run(group,wait=0):
    work=jobs(group);res={};start=time.monotonic()
    while len(res)<len(work):
        todo=[(path,tag) for path,tag in work if path not in res]
        progress=False
        for path,tag in todo:
            if not path.is_file() or not zipfile.is_zipfile(path):continue
            x=replay_one(path,tag)
            res[path]=x;progress=True
            if len(res)%4==0 or len(res)==1:print(group,len(res),len(work),path.stem,'success',x['row']['success'],flush=True)
        if not progress:
            if time.monotonic()-start>wait:raise FileNotFoundError(todo[0][0])
            time.sleep(5)
    if not work:raise ValueError(group)
    summarize(group,[res[p] for p,_ in work])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('groups',nargs='*',default=['holdout'])
    ap.add_argument('--wait',type=int,default=0,help='max total seconds to wait for missing recordings')
    args=ap.parse_args()
    for group in args.groups:run(group,args.wait)
