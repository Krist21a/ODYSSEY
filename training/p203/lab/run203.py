"""Reintegrate G1 under logged actuator commands only, then derive work/landing metrics."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, csv, json, argparse, time, hashlib
import numpy as np
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path.insert(0,str(T))
from p202.lab import force, metrics
from p202.lab.force import digest,mj
TRACE=T/'p203/run/test/traces'
SEEDS=range(2108300,2108316)
TAGS=('P201','P202','P203')
examples=[T/'p201/run/release/movie.npz',T/'p202/stance/movie.npz',T/'p203/run/movie.npz']

def read(path):return json.loads(path.read_text(encoding='utf-8'))
def convert(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,np.ndarray):return v.tolist()
    raise TypeError(str(type(v)))
def write(path,o):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(o,ensure_ascii=False,indent=2,default=convert,allow_nan=False)+'\n',encoding='utf8')
def table(path,data):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in data for k in x)))
        w.writeheader();w.writerows(data)
def jobs(group,tags):
    if group=='film':return [(p,n) for p,n in zip(examples,TAGS) if n in tags]
    if group=='challenge':
        cases=read(T/'p20/run/cases.json')
        return [(TRACE/f"{c['seed']}_P203.npz",'P203') for c in cases['hard']+cases['negative']]
    return [(TRACE/f"{i}_{k}.npz",k) for i in SEEDS for k in tags]
def replay(args):
    path,k,group,cache,wait,refresh=args
    for it in range(1+wait):
        if path.exists():
            import zipfile
            if zipfile.is_zipfile(path):break
        if it==wait:raise FileNotFoundError(path)
        time.sleep(1)
    name=k+'_'+path.name if group=='film' else path.name
    dst=O/group/'forces'/name
    if refresh:
        a=force.load(path);f=force.replay(a)
        f.update(source=digest(path),script=digest(Path(force.__file__)))
        dst.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dst,**f)
    else:
        a,f=force.get(path,dst)
    if cache:return name
    from whole import extend
    r,events=metrics.measure(a,f)
    case=json.loads(str(a['scenario']))
    init=hashlib.sha256(a['qpos'][0].tobytes()+a['qvel'][0].tobytes()).hexdigest()
    r.update(tag=k,initial_hash=init,path=path.relative_to(T).as_posix(),cache=name,force_sha=digest(dst))
    samples,h=extend(a,f,r,events,case)
    dst2=O/group/'kinematics'/name;dst2.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dst2,**h)
    r['kin_sha']=digest(dst2)
    add=lambda seq:[dict(tag=k,seed=r['seed'],**v) for v in seq]
    return r,add(events),add(samples),case
def run(group,tags,workers,cache=False,wait=0,refresh=False):
    todo=jobs(group,tags)
    rows=[];land=[];phases=[];initial={};seeds={}
    with ProcessPoolExecutor(workers) as pool:
        for i,v in enumerate(pool.map(replay,[(p,n,group,cache,wait,refresh) for p,n in todo])):
            if cache:
                print(v,flush=True)
                continue
            r,e,h,c=v
            seed=r['seed']
            assert seeds.setdefault(seed,c)==c and initial.setdefault(seed,r['initial_hash'])==r['initial_hash']
            rows.append(r);land+=e;phases+=h
            if i%8==7 or group=='film' or i==len(todo)-1:
                print(group,i+1,r['tag'],seed,r['success'],r.get('last3'),flush=True)
    if cache:return
    dst=O/group
    if set(tags)!=set(TAGS) and group!='challenge':dst=dst/'partial'
    dst.mkdir(exist_ok=True,parents=True)
    sources=[Path(force.__file__),Path(metrics.__file__),O/'whole.py',O/'run203.py',T/'p20/arm/audit.py',T/'p116/cabinet.py']
    write(dst/'scenarios.json',seeds)
    write(dst/'manifest.json',dict(mujoco=mj.__version__,scripts={p.relative_to(T).as_posix():digest(p) for p in sources},
       raw={r['path']:r['source'] for r in rows},forces={r['cache']:r['force_sha'] for r in rows},kinematics={r['cache']:r['kin_sha'] for r in rows}))
    write(dst/'trials.json',rows);table(dst/'trials.csv',rows)
    table(dst/'landings.csv',land);table(dst/'phases.csv',phases)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tags',nargs='*',default=list(TAGS))
    ap.add_argument('--group',choices=('film','holdout','challenge','all'),default='holdout')
    ap.add_argument('--workers',type=int,choices=(1,2,3),default=3)
    ap.add_argument('--wait',type=int,default=0)
    ap.add_argument('--cache',action='store_true');ap.add_argument('--refresh',action='store_true')
    args=ap.parse_args()
    assert set(args.tags)<=set(TAGS)
    for g in ('film','holdout','challenge') if args.group=='all' else [args.group]:
        run(g,args.tags,args.workers,args.cache,args.wait,args.refresh)
