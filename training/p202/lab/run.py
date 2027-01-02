"""python -B p202/lab/run.py P20 P201 P202"""
from concurrent.futures import ProcessPoolExecutor
import argparse,json,csv
import numpy as np
from force import T,O,BASE,get,digest,mj
from metrics import measure
TRACES=T/'p202/run/test/traces'
SEEDS=range(2084100,2084116)

def convert(obj):
    if isinstance(obj,np.generic):return obj.item()
    raise TypeError(str(type(obj)))

def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,default=convert,indent=2)+'\n',encoding='utf-8')

def table(path,data):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in data for k in x)))
        w.writeheader();w.writerows(data)

def job(args):
    path,tag,folder=args
    a,f=get(path,folder/('P202_movie.npz' if path==T/'p202/run/movie.npz' else path.name))
    row,ev=measure(a,f)
    scenario=json.loads(str(a['scenario']))
    return dict(tag=tag,file=path.name,**row),[dict(tag=tag,seed=row['seed'],**e) for e in ev],scenario

def collect(tags,workers,baseline=False,extra=False):
    dest=O/('baseline' if baseline else 'challenge' if extra else 'holdout')
    inputs=list(zip(BASE,['P20','P201'])) if baseline else [(TRACES/f'{i}_{k}.npz',k) for k in tags for i in SEEDS]
    if baseline:inputs.append((T/'p202/run/movie.npz','P202'))
    if extra:
        cases=json.loads((T/'p20/run/cases.json').read_text(encoding='utf8'))
        inputs=[(TRACES/f"{c['seed']}_P202.npz",'P202') for c in cases['negative']+cases['hard']]
    jobs=[(p,k,dest if baseline else dest/'forces') for p,k in inputs]
    data=[];log=[];scenarios={}
    with ProcessPoolExecutor(workers) as pool:
        for row,ev,c in pool.map(job,jobs):
            assert scenarios.setdefault(row['seed'],c)==c
            data.append(row);log.extend(ev)
            print(row['tag'],row['seed'],row['success'],row.get('last3'),row.get('readjust'),flush=True)
    table(dest/'trials.csv',data);table(dest/'landings.csv',log)
    write(dest/'trials.json',data);write(dest/'scenarios.json',scenarios)
    write(dest/'manifest.json',dict(mujoco=mj.__version__,sources={str(p.relative_to(T)):digest(p) for p,k in inputs},
        replay={str(p.relative_to(T)):digest(p) for p in [O/'force.py',O/'metrics.py',O/'run.py',T/'p116/cabinet.py',T/'p20/arm/audit.py']},
        force_files={k+'/'+p.name:digest(folder/('P202_movie.npz' if p==T/'p202/run/movie.npz' else p.name)) for p,k,folder in jobs}))
    return data
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tags',nargs='*',default=['P20','P201','P202'])
    ap.add_argument('--workers',type=int,default=3,choices=(1,2,3))
    ap.add_argument('--baseline',action='store_true')
    ap.add_argument('--extra',action='store_true')
    ap.add_argument('--all',action='store_true')
    args=ap.parse_args()
    assert set(args.tags)<=set(('P20','P201','P202')) and not(args.extra and args.baseline)
    if args.all:
        collect(args.tags,args.workers,True)
        collect(args.tags,args.workers)
        collect(args.tags,args.workers,False,True)
    else:collect(args.tags,args.workers,args.baseline,args.extra)
