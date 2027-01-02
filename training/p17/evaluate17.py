"""Deterministic paired tasks on independent seeds. No optimizer is called in this file."""
from scores import *
from field import course
import csv,argparse
from collections import defaultdict,Counter
MODELS={'old':('p16',None),'prior':('reflex',None),'joint':('reflex','joint'),
        'mixed':('mixed','mixed'),'low':('lunar','lunar'),'rough':('terrain','terrain'),
        'lift':('sweep','sweep'),'curb':('curb','curb'),'tread':('climb','tread'),
        'ledge':('ledge','ledge')}
NORMAL=['old','prior','joint','mixed']
LOW=['old','mixed','low']
def trials():
    # Uniform sampling in time, direction and impulse within each declared stratum.
    for group,n,seq in [('clean',12,781000),('one',64,782000),('chain',48,783000),('brake',16,784000)]:
        for i in range(n):
            seed=seq+i;rng=np.random.default_rng(seed+22019)
            v=float(rng.uniform(.165,.213));w=[0.,.26,0.,-.26][i%4]
            mu=.6;events=[]
            if group=='one':
                events.append([rng.integers(37,150),rng.uniform(4,11),rng.uniform(-180,180)])
            if group=='chain':
                mu=rng.uniform(.32,.86)
                events=[[rng.integers(50,86),rng.uniform(4.,9.),rng.uniform(-180,180)],
                        [rng.integers(137,172),rng.uniform(3.5,8.),rng.uniform(-180,180)]]
            if group=='brake':
                events.append([rng.integers(246,253),rng.uniform(3.,8.),rng.uniform(-180,180)])
            s=case(seed,v,w,events,325,25,80,mu=mu)
            if group=='brake':s['brake']=True
            yield group,s,NORMAL
    for i in range(44):
        seed=785000+i;rng=np.random.default_rng(seed+22019)
        v=float(rng.uniform(.16,.208));w=[0.,.26,0.,-.26][i%4]
        events=[] if i<12 else [[rng.integers(43,136),rng.uniform(3.,7.),rng.uniform(-180,180)]]
        s=case(seed,v,w,events,325,25,80,g=4.)
        yield ('lowquiet' if i<12 else 'lowpush'),s,LOW
        if events:
            yield 'matched',dict(s,g=9.81),['old','mixed']
def outdoor():
    for j,kind in enumerate(['sill','shards','gap','riser','lane','high','route']):
        for i in range(8):
            seed=788000+100*j+i;rng=np.random.default_rng(seed+22019)
            s=course(seed,kind,mu=rng.uniform(.45,.76),v=rng.uniform(.183,.207))
            yield kind,s,['old','mixed','rough','lift','curb','tread','ledge']
def run_one(req):
    group,s,policies=req
    ans=[]
    for key in policies:
        mod,src=MODELS[key]
        dst='traces/'+group+'_'+str(s['seed'])+'_'+key+'.npz'
        run=rollout(s,mod,params(src),OUT/dst)
        m=stats(run,s)
        ans.append(dict(group=group,policy=key,**m,path=dst))
    return ans
def dump(rows,where):
    where.parent.mkdir(exist_ok=True,parents=True)
    where.with_suffix('.json').write_text(encode(rows),encoding='utf8')
    with where.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    print(len(rows),'rows',sum(x['n'] for x in rows),'steps')
    tree=defaultdict(lambda:defaultdict(list))
    for row in rows:tree[row['group']][row['policy']].append(row)
    for g,k in tree.items():
        print(g,'|',len(next(iter(k.values()))),' | '.join(a+': '+str(sum(r['success'] for r in v))+'/'+str(sum(r['survival'] for r in v)) for a,v in k.items()),flush=True)
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('part',choices=['motion','field','combine'])
    arg.add_argument('--workers',type=int,default=9)
    a=arg.parse_args()
    if a.part=='combine':
        joined=sum([json.loads((OUT/(key+'.json')).read_text(encoding='utf8')) for key in ('motion','field')],[])
        dump(joined,OUT/'episodes')
    else:
        dst=OUT/a.part
        if dst.with_suffix('.json').exists():raise FileExistsError(dst)
        (OUT/'traces').mkdir(exist_ok=True,parents=True)
        plans=list(trials() if a.part=='motion' else outdoor())
        (OUT/(a.part+'_cases.json')).write_text(encode(plans),encoding='utf8')
        records=[]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for j,res in enumerate(pool.map(run_one,plans)):
                records.extend(res)
                if j%30==29:print(j+1,'/',len(plans),flush=True)
        dump(records,dst)
