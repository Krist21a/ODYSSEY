"""Independently replay the post-landing support variant without overwriting the original trial ledger."""
from eval205 import O,T,RUN,force,replay_one,read,write,table,time,np,zipfile,SCRIPTS,mj
import json,sys,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
TARGET=RUN/'support'
OUT=O/'support'


def jobs():
    cfg=read(TARGET/'protocol.json')
    assert cfg['source']==force.digest(RUN/'frozen.npz')
    assert cfg['code']==force.digest(RUN.parent/'balance205.py')
    assert [x['seed'] for x in cfg['test']]==list(range(2158100,2158200))
    return [(grp,case) for grp in ['prior','test','extended'] for case in cfg[grp]]


def one(job):
    group,c=job;seed=c['seed'];p=TARGET/f'{seed}_support.npz'
    deadline=time.monotonic()+2100
    while not (p.is_file() and zipfile.is_zipfile(p)):
        if time.monotonic()>deadline:raise FileNotFoundError(p)
        time.sleep(4.)
    x=replay_one(p,'support')
    assert x['scenario']==c
    r=x['row'];r['split']=group
    with np.load(p) as z,np.load(RUN/'frozen.npz') as f:
        np.testing.assert_array_equal(f['params'],z['policy205'])
        assert json.loads(str(z['result']))['family']=='P2.0.5_capture'
        if r['operation_start'] is not None:
            point=z['qpos'][round(r['operation_start']/.02),:2]
            r['dx_cm'],r['dy_cm']=100*(point-np.array([c['dist'],c['side']]))
        if group!='test':
            other=RUN/('traces' if group=='prior' else 'extended')/f'{seed}_P205.npz'
            with np.load(other) as old:
                assert json.loads(str(old['scenario']))==c
                elapsed=r['approach_done']
                n=len(old['time']) if elapsed is None else round((elapsed+.60)/.02)
                for k in ('qpos','qvel','ctrl','com'):np.testing.assert_array_equal(old[k][:n],z[k][:n])
                r['common_prefix_samples']=n
    return x


def work(first,stop,workers):
    deadline=time.monotonic()+1800
    while not (TARGET/'protocol.json').is_file():
        if time.monotonic()>deadline:raise FileNotFoundError(TARGET/'protocol.json')
        time.sleep(3)
    todo=jobs()[first:stop]
    def log(xs):
        for k,x in enumerate(xs):
            r=x['row']
            if k%4==0 or k==len(todo)-1 or not r['success']:
                print(first+k,r['split'],r['seed'],r['success'],r['fall'],flush=True)
    if workers==1:log(map(one,todo))
    else:
        with ProcessPoolExecutor(workers) as pool:log(pool.map(one,todo))


def summarize():
    from p205.lab.support_report import report
    todo=jobs();ledger={r['seed']:r for r in read(TARGET/'results.json')}
    assert len(ledger)==len(todo)
    OUT.mkdir(exist_ok=True,parents=True)
    rows=[];events=[];phases=[]
    for job in todo:
        x=one(job);r=x['row'];item=ledger[r['seed']]
        assert (r['source'],r['hash'],r['success'],r['split'])==(item['sha'],item['hash'],item['success'],item['part'])
        rows.append(r)
        for k,ls in [('events',events),('phases',phases)]:
            ls.extend(dict(seed=r['seed'],split=r['split'],**v) for v in x[k])
    write(OUT/'trials.json',rows);table(OUT/'trials.csv',rows)
    table(OUT/'landings.csv',events);table(OUT/'rollover.csv',phases)
    report(rows)
    write(OUT/'verification.json',dict(episodes=len(rows),substeps=sum(r['verified_substeps'] for r in rows),
       scripts={**SCRIPTS,**{p.relative_to(T).as_posix():force.digest(p) for p in (Path(__file__),O/'support_report.py')}},
       policy=force.digest(RUN/'frozen.npz'),protocol=force.digest(TARGET/'protocol.json'),ledger=force.digest(TARGET/'results.json'),
       mujoco=mj.__version__,numpy=np.__version__,prefixes=sum('common_prefix_samples' in r for r in rows),report=force.digest(OUT/'report.md')))
    print(len(rows),sum(r['verified_substeps'] for r in rows),'steps verified')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--first',type=int,default=0);ap.add_argument('--stop',type=int,default=None)
    ap.add_argument('--workers',type=int,choices=[1,2,3],default=2)
    ap.add_argument('--summarize',action='store_true')
    args=ap.parse_args()
    if args.summarize:summarize()
    else:
        work(args.first,args.stop,args.workers)
        if args.first==0 and args.stop is None:summarize()
