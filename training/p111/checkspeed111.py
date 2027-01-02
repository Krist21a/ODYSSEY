"""Profile complete policy calls separately from dynamics on the same free G1.
The paced loop also counts wall-clock deadline misses and keeps all outliers.
"""
from core111 import *
from time import perf_counter_ns,sleep
def describe(samples):
    x=np.asarray(samples,float)
    if not len(x):return dict(n=0)
    return dict(n=len(x),p50=np.median(x),p95=np.percentile(x,95),p99=np.percentile(x,99),max=x.max(),over20=int((x>20.).sum()))
def test(s,typ,pace=False):
    from release111 import Controller
    g=environment('flat');m=g.model;d=g.data
    m.opt.gravity[:]=(0,0,-9.81);m.geom_friction[g._feet,0]=s['mu'];g.reset(s['seed'],False)
    cmd,force=plan(s);cue=schedule(s)
    agent=Controller() if typ=='p111' else Teacher()
    state=SimpleNamespace(data=SimpleNamespace(qpos=d.qpos.view(),qvel=d.qvel.view()),dt=DT)
    state.data.qpos.flags.writeable=False;state.data.qvel.flags.writeable=False
    scan=[];every=[];cycle=[];jitter=[];failed=[];arr=[]
    start=perf_counter_ns()
    for i in range(s['n']):
        target=start+i*20000000
        if pace:
            before=target-perf_counter_ns()
            if before>550000:sleep((before-500000)*1e-9)
            while perf_counter_ns()<target:pass
        n0=len(agent.decisions)
        begin=perf_counter_ns()
        a=agent.act(state,cmd[i,0],cmd[i,1],int(cue[i]))
        wall=(perf_counter_ns()-begin)*1.e-6
        d.ctrl[:]=np.clip(g.stand+np.clip(a,-1.5,1.5),g._lo,g._hi)
        d.xfrc_applied[g._torso,:2]=force[i+1]
        mj.mj_step(m,d,nstep=10);mj.mj_fwdPosition(m,d)
        end=perf_counter_ns()
        if pace:
            jitter.append((begin-target)*1.e-6)
            if end>target+20000000:failed.append(i)
        if len(agent.decisions)>n0:scan.append(wall)
        every.append(wall);cycle.append((end-begin)*1.e-6)
        if d.qpos[2]<.58 or math.hypot(*d.qpos[4:6])>math.sin(.39):break
    elapsed=(perf_counter_ns()-start)*1.e-9
    return dict(seed=s['seed'],version=typ,pace=pace,wall_s=elapsed,steps=i+1,finished=i+1==s['n'],
        act=every,cycle=cycle,decision=scan,internal=agent.plan_ms,deadlines=failed,dispatch_lag=jitter)
def measure():
    from release111 import Controller
    staged=('--pilot' in sys.argv)
    samples=[s for g,c,s in load(TEST/'specs.json') if s['seed'] in (5812204,5812209,5812289,5812256,5812216,2884501)]
    check=[s for s in samples if s['seed'] in (5812209,5812204,5812256)]
    if not staged:
        extra=load(DEST/'specs.json')
        samples+=[s for g,c,s in extra if g=='push' and s['seed']<6812206]
    # Warm process and libraries, never re-use action state across episodes.
    warm=spec_at(6693812)
    test(warm,'p111');test(warm,'p110')
    batches={'student':[test(s,'p111') for s in samples],'teacher':[test(s,'p110') for s in samples]}
    if not staged:
        batches['paced']=[test(s,'p111',True) for s in check]
    info={}
    for kind,items in batches.items():
        stats={k:describe([v for trial in items for v in trial[k]]) for k in ('act','cycle','decision','internal','dispatch_lag')}
        stats.update(elapsed_s=sum(r['wall_s'] for r in items),total_steps=sum(r['steps'] for r in items),
            deadline_misses=sum(len(r['deadlines']) for r in items),completed=sum(r['finished'] for r in items))
        print(kind,encode(stats),flush=True)
        info[kind]=stats
    save(R/('pilot/speed.json' if staged else 'speed.json'),dict(overview=info,trials=batches))
if __name__=='__main__':measure()
