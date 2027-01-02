"""Paired rollouts; resumption validates input hashes. Expensive P1.10 tracks are cached only for filmmaking."""
from select112 import *
from evaluate19 import hand_stats
import csv,os
from concurrent.futures import as_completed
CACHE=E12/'cache'
def evaluate(task):
    g,kind,s,name=task
    path=CACHE/f"{s['seed']}_{name}.npz" if name=='p110' else None
    r,c=episode(name,s,path=path)
    m=dict(summarize(r),suite=g,kind=kind,family=name,hash=fingerprint(r),**metrics(r),**measure_h(r),**hand_stats(r))
    m['selections']=[[i,age,c.menu[j][0]] for i,age,j,_ in c.decisions]
    m['plans']=len(c.decisions)
    m['slope']=s.get('slope',0.);m['exposures']=sum(r.n>=x[0]+5 for x in s['pulses'])
    m['active_steps']=getattr(c,'interventions',0)
    m['preparations']=getattr(c.actor,'starts',0)
    if getattr(c,'ground',None):
        m['detected_slope']=float(np.degrees(np.arctan(c.ground.gradient[0])))
        m['edge_cm']=100*c.ground.edge
    if g=='slope':
        theta=np.deg2rad(m['slope'])
        gap=r.ft[:,:,2]*np.cos(theta)-r.ft[:,:,0]*np.sin(theta)
        m['sole_min_mm']=1000*gap.min()
        contact=gap[r.ct]
        m['stance_median_mm']=1000*np.median(np.abs(contact)) if len(contact) else None
    if g=='push' and name in FAMS:
        twin,_=episode(name,no_push(s));m.update(assess(r,twin))
        m['twin_hash']=fingerprint(twin)
        m['twin_alive']=int(not twin.fall)
        t=s['pulses'][0][0]
        if not r.fall and not twin.fall:
            a=slice(t+1,t+56)
            m['paired_h_rms']=float(np.sqrt(np.mean(np.sum((r.angmom[a]-twin.angmom[a])**2,axis=1))))
            m['paired_late_arm_deg']=float(np.degrees(np.sqrt(np.mean((r.q[t+47:t+71,22:]-twin.q[t+47:t+71,22:])**2))))
    return m

def jobs(suite):
    plans=load(E12/'specs.json')
    for g,kind,s in plans:
        families={'baseline':('p110',),'previous':('p111',),'new':('p112',),
            'extra':dict(push=['no_h','arms_off'] if s['seed']%3!=1 else ['causal'],triple=['no_h','arms_off','causal'],chain=['no_blend','causal'],
                        walk=[],slope=['no_ground'],shards=['no_ground'],riser=['no_ground'])[g]}[suite]
        for name in families:yield g,kind,s,name
def key(task):return task[2]['seed'],task[3]
def trial(workers,suites):
    if any(name in ('new','extra') for name in suites):seal()
    CACHE.mkdir(exist_ok=True,parents=True)
    rows={};start=time.perf_counter()
    units=[(a,t) for a in suites for t in jobs(a)]
    wanted=[key(t) for a,t in units]
    for a in suites:
        path=E12/(a+'.jsonl')
        if path.exists():
            for line in path.read_text(encoding='utf8').splitlines():
                x=json.loads(line)
                assert x['scenarios_sha']==digest(E12/'specs.json')
                rows[x['seed'],x['family']]=x
    sha=digest(E12/'specs.json')
    # Bound cached robot models in each process. Recycle at the first non-plane map.
    for rough in (False,True):
        todo=[(a,t) for a,t in units if key(t) not in rows and (t[2]['terrain']!='flat')==rough]
        if not todo:continue
        n=min(workers,4) if rough else workers
        todo.sort(key=lambda x:0 if x[1][0]=='slope' else 1)
        with ProcessPoolExecutor(n) as pool:
            pending={pool.submit(evaluate,t):a for a,t in todo}
            for job in as_completed(pending):
                a=pending[job];x=job.result();x['scenarios_sha']=sha
                rows[x['seed'],x['family']]=x
                with (E12/(a+'.jsonl')).open('a',encoding='utf8') as fp:fp.write(encode(x)+'\n')
                if len(rows)%20==0:print(len(rows),'/',len(wanted),round(time.perf_counter()-start,2),flush=True)
    for a in suites:
        data=[rows[key(t)] for t in jobs(a)]
        save(E12/(a+'.json'),data)
        for g in dict.fromkeys(x['suite'] for x in data):
            sel=[x for x in data if x['suite']==g]
            print(a,g,len(sel),[sum(v[k] for v in sel) for k in ('alive','done','precise','plans')])
def write_rows(file,records):
    save(E12/(file+'.json'),records)
    with (E12/(file+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)));wr.writeheader();wr.writerows(records)
def merge():
    seal()
    plans=load(E12/'specs.json')
    d={(r['seed'],r['family']):r for n in ('baseline','previous','new') for r in load(E12/(n+'.json'))}
    assert len(d)==3*len(plans)
    rows=[d[s['seed'],k] for g,c,s in plans for k in FAMS]
    assert all(x['scenarios_sha']==digest(E12/'specs.json') for x in rows)
    write_rows('episodes',rows)
    if (E12/'extra.json').exists():write_rows('variants',load(E12/'extra.json'))
    print('main',len(rows))
if __name__=='__main__':
    if sys.argv[1]=='merge':merge()
    else:trial(int(sys.argv[1]),sys.argv[2:])
