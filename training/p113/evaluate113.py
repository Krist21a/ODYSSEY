"""Evaluate frozen controllers, including the baselines, on a common manifest."""
from core113 import *
import csv
from concurrent.futures import as_completed
def transfer(r):
    # CoM lateral acceleration, direction changes and contact timing are measured, not model outputs.
    a=r.s['a']+25;b=min(r.s['b'],r.n)
    if b-a<18:return {}
    mask=np.linalg.norm(r.cmd[a:b],axis=1)>.01
    if not mask.any():return {}
    rms=lambda x:float(np.sqrt((x*x).mean()))
    v=np.gradient(r.com,DT,axis=0)
    acc=np.gradient(v,DT,axis=0)
    jerk=np.gradient(acc,DT,axis=0)
    def lat(m):return (-np.sin(r.t[a:b,3])*m[a:b,0]+np.cos(r.t[a:b,3])*m[a:b,1])[mask]
    ev=landing_events(r);t=[i for i,j in ev if a<=i<b and mask[i-a]]
    dots=np.diff(t);dots=dots[(dots>5)&(dots<=35)]
    return dict(com_lat_accel=rms(lat(acc)),com_lat_jerk=rms(lat(jerk)),com_lateral_cm=rms(lat(r.com[:,:2]-r.ref[:r.n+1,:2]))*100,
                com_vel_z=rms(v[a:b,2][mask]),contact_sd_ms=float(dots.std()*20) if len(dots)>2 else None,
                dual_support=float(np.mean(r.ct[a:b][mask].all(axis=1))))
def simulate(name,s):
    if name in ('p111','p112'):return episode(name,s)
    from policy113 import run13
    return run13(name,s)
def evaluate(task):
    g,kind,s,name=task
    r,c=simulate(name,s)
    m=dict(summarize(r),suite=g,kind=kind,family=name,hash=fingerprint(r),**transfer(r),**metrics(r),**measure_h(r),**hand_stats(r))
    if hasattr(c,'servo'):
        m.update(mpc_solves=c.servo.solves,wbc_calls=c.servo.calls,max_correction=c.servo.largest,mpc_mean_cm=100*c.servo.stepsize/max(1,c.servo.solves))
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
    if g=='push' and name in VERSIONS:
        twin,_=simulate(name,no_push(s));m.update(assess(r,twin))
        m['twin_hash']=fingerprint(twin)
        m['twin_alive']=int(not twin.fall)
        t=s['pulses'][0][0]
        if not r.fall and not twin.fall:
            a=slice(t+1,t+56)
            m['paired_h_rms']=float(np.sqrt(np.mean(np.sum((r.angmom[a]-twin.angmom[a])**2,axis=1))))
            m['paired_late_arm_deg']=float(np.degrees(np.sqrt(np.mean((r.q[t+47:t+71,22:]-twin.q[t+47:t+71,22:])**2))))
    return m

def jobs(suite):
    plans=load(E13/'specs.json')
    for g,kind,s in plans:
        families={'baseline':['p111'],'previous':['p112'],'new':['p113'],
            'height':(['height','range112'] if g in ('riser','shards') else ['height'] if g=='slope' else []),
            'extra':dict(push=['no_mpc','no_wbc'] if s['seed']%2==0 else [],triple=['no_mpc','no_wbc'],
                   burst=['no_mpc','no_wbc'],chain=['old_flow','causal','no_wbc'],walk=['no_wbc'],slope=[],shards=[],riser=[])[g]}[suite]
        for name in families:yield g,kind,s,name
def key(task):return task[2]['seed'],task[3]
def trial(workers,suites):
    if any(name not in ('baseline','previous') for name in suites):
        from freeze113 import verify
        verify()
    else:previous_seal()
    rows={};start=time.perf_counter()
    units=[(a,t) for a in suites for t in jobs(a)]
    wanted=[key(t) for a,t in units]
    for a in suites:
        path=E13/(a+'.jsonl')
        if path.exists():
            for line in path.read_text(encoding='utf8').splitlines():
                x=json.loads(line)
                assert x['scenarios_sha']==digest(E13/'specs.json')
                rows[x['seed'],x['family']]=x
    sha=digest(E13/'specs.json')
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
                with (E13/(a+'.jsonl')).open('a',encoding='utf8') as fp:fp.write(encode(x)+'\n')
                if len(rows)%20==0:print(len(rows),'/',len(wanted),round(time.perf_counter()-start,2),flush=True)
    for a in suites:
        data=[rows[key(t)] for t in jobs(a)]
        save(E13/(a+'.json'),data)
        for g in dict.fromkeys(x['suite'] for x in data):
            sel=[x for x in data if x['suite']==g]
            print(a,g,len(sel),[sum(v[k] for v in sel) for k in ('alive','done','precise','plans')])
def write_rows(file,records):
    save(E13/(file+'.json'),records)
    with (E13/(file+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)));wr.writeheader();wr.writerows(records)
def merge():
    from freeze113 import verify
    verify()
    plans=load(E13/'specs.json')
    d={(r['seed'],r['family']):r for n in ('baseline','previous','new') for r in load(E13/(n+'.json'))}
    assert len(d)==3*len(plans)
    rows=[d[s['seed'],k] for g,c,s in plans for k in VERSIONS]
    assert all(x['scenarios_sha']==digest(E13/'specs.json') for x in rows)
    write_rows('episodes',rows)
    variants=[x for name in ('height','extra') if (E13/(name+'.json')).exists() for x in load(E13/(name+'.json'))]
    if variants:write_rows('variants',variants)
    print('main',len(rows))
if __name__=='__main__':
    if sys.argv[1]=='merge':merge()
    else:trial(int(sys.argv[1]),sys.argv[2:])
