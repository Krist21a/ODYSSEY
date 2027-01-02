"""Recompute old, paired and extended holdouts independently. Run from training."""
from pathlib import Path
import sys,time,json,argparse,hashlib,zipfile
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
SOURCES=[Path(__file__)]+[T/'p204/lab'/n for n in ('sole.py','phase204.py','replay204.py')]+[T/n for n in ('p202/lab/force.py','p202/lab/metrics.py','p203/lab/whole.py','p20/arm/audit.py','p116/cabinet.py')]
SCRIPTS={p.relative_to(T).as_posix():force.digest(p) for p in SOURCES}
VER=hashlib.sha256(json.dumps([mj.__version__,np.__version__,SCRIPTS],sort_keys=True).encode()).hexdigest()


def audit(path,tag):
    a=force.load(path); c=json.loads(str(a['scenario']))
    v=Visitor(a); f=v.replay(a); f['source']=force.digest(path)
    r,e=metrics.measure(a,f)
    r.update(tag=tag,path=path.relative_to(T).as_posix(),initial_hash=hashlib.sha256(a['qpos'][0].tobytes()+a['qvel'][0].tobytes()).hexdigest())
    _,h=extend(a,f,r,e,c)
    movement(a,r,h)
    p=load_metrics(a,f,r,h,v.rows)
    s=r.get('approach_done')
    if s is not None:
        t=f['time2']
        run=(t>1)&(t<s-.75)
        F=f['ground'].sum(2)[:,:,2]/f['weight']
        one=(F>.02).sum(1)==1
        times=[2*(b-a0) for a0,b in metrics.spans(one) if b-a0>=40 and run[a0] and run[b-1]]
        if times:
            r['ss_ms']=np.median(times)
            r['ss_fraction']=one[run].mean()
        strides=[k for k in e if 1.<k['on_s']<s-.75]
        if strides:
            gaps=[k['gap_cm'] for k in strides]
            r['short15']=np.mean(np.array(gaps)<15.)
            r['short18']=np.mean(np.array(gaps)<18.)
            r['p10_gap_cm']=np.quantile(gaps,.10)
            legs=[[k['gap_cm'] for k in strides if k['side']==leg] for leg in ['L','R']]
            if all(legs):r['asym_cm']=abs(np.mean(legs[0])-np.mean(legs[1]))
        anchor=r.get('anchor_s')
        if anchor is not None:
            left=[k for k in e if k['on_s']<=anchor][-3:]
            for j,k in enumerate(reversed(left),1):r[f'last{j}_advance_cm']=k['dx_cm']
            after=[k for k in e if k['off_s']>=anchor and k['on_s']<=(r.get('door_contact') or t[-1])]
            r.update(reloaded=int(bool(after)),post_unload_ms=sum(k['unloaded_ms'] for k in after))
        if r.get('door_contact') is not None:
            r['settle_to_door_s']=r['door_contact']-s
    return dict(row=r,events=e,phases=p,scenario=c)


def jobs(group):
    cfg=read(RUN/'protocol.json')
    assert [c['seed'] for c in cfg['test']]==list(range(2155100,2155200))
    if group=='extended':
        return [(RUN/'extended'/f"{c['seed']}_P205.npz",'P205') for c in cfg['extended']]
    return [(TR/f"{c['seed']}_{tag}.npz",tag) for i,c in enumerate(cfg['test'])
            for tag in (cfg['ablation'] if i<cfg['paired'] else ['P205'])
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
    if (O/'report205.py').is_file():
        from p205.lab.report205 import report
        report(out,rows,mocap(src))


def run(group,wait=0):
    work=jobs(group);res={};start=time.monotonic()
    if not work:raise ValueError(group)
    with ProcessPoolExecutor(2) as pool:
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
