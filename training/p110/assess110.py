"""All live versions share the same task and external disturbances, plus a no-push twin."""
from common110 import *
from concurrent.futures import ProcessPoolExecutor
from diagnostics import assess,no_push
from evaluate19 import human_score,hand_stats,support
import csv
from release110 import Controller

def checkseal():
    stamp=load(OUT/'lock.json')
    for f,h in stamp['hashes'].items():assert digest(HOME/f)==h,f
    return stamp

def single(name,s,logs):
    if name!='p110':return run(name,s)
    def create(p):
        obj=Controller();logs.append(obj)
        return obj
    return rollout(s,create)
def evaluate(task):
    group,kind,s,name=task
    current=[];other=[]
    r=single(name,s,current)
    m=dict(human_score(r),**support(r),**hand_stats(r),suite=group,category=kind,family=name,hash=fingerprint(r))
    if current:
        c=current[0]
        m.update(plans=len(c.decisions),first_plan=c.decisions[0][0] if c.decisions else None,
                 plan_times=c.plan_ms,skills=[c.menu[k][0] for _,_,k,_ in c.decisions])
    if s['pulses']:
        r0=single(name,no_push(s),other)
        m.update(assess(r,r0))
        m.update(twin_hash=fingerprint(r0),twin_alive=int(not r0.fall),twin_n=r0.n,twin_plans=len(other[0].decisions) if other else None)
        if current:m['decision_trace']=current[0].decisions
    return m
def main(n):
    checkseal();specs=load(TEST/'specs.json')
    jobs=[(g,t,s,k) for g,t,s in specs for k in FAMILIES]
    part=TEST/'progress.jsonl'
    completed=[json.loads(r) for r in part.read_text(encoding='utf8').splitlines()] if part.exists() else []
    for j,r in zip(jobs,completed):
        assert r['family']==j[3] and r['seed']==j[2]['seed']
    started=time.perf_counter()
    with ProcessPoolExecutor(n) as pool,part.open('a',encoding='utf8') as fp:
        for row in pool.map(evaluate,jobs[len(completed):]):
            completed.append(row);fp.write(encode(row)+'\n');fp.flush()
            if len(completed)%45==0 or row['suite']=='example':
                print(len(completed),'/',len(jobs),row['seed'],row['family'],row['reason'],round(time.perf_counter()-started,1),flush=True)
    assert len(completed)==603
    legacy={(r['seed'],r['family']):r['hash'] for r in load(EVAL/'episodes.json')}
    compare=[r for r in completed if (r['seed'],r['family']) in legacy]
    assert len(compare)==98 and all(r['hash']==legacy[r['seed'],r['family']] for r in compare)
    save(TEST/'episodes.json',completed)
    with (TEST/'episodes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        keys=list(dict.fromkeys(k for x in completed for k in x))
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(completed)
    print('Matched historical 98/98 trajectories')
    for group in ('straight','chain','example','new','challenge'):
        for name in FAMILIES:
            rows=[r for r in completed if r['suite']==group and r['family']==name]
            print(group,name,len(rows),[sum(x.get(k) or 0 for x in rows) for k in ('alive','precise','recovered','step_adjusted','step_recovered','resumed','same_cue_resumed','step_resumed')])
    print('identical unforced',
        sum(x['hash']==y['hash'] for x,y in zip(completed[1::3],completed[2::3]) if x['suite'] in ('straight','chain')),
        sum(x.get('twin_hash')==y.get('twin_hash') for x,y in zip(completed[1::3],completed[2::3]) if 'twin_hash' in x))
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 8)
