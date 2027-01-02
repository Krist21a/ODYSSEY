"""Three policies paired on command, push, ground and reset. Abbreviated history is reused only for P1.9 and P1.10."""
from core111 import *
from evaluate19 import human_score,hand_stats,support
from release111 import driver
import csv
def seal():
    f=load(R/'freeze.json')
    for key,value in f['hashes'].items():assert digest(TRAIN/key)==value,key
    return f
def single(s,name):
    record=[]
    def construct(p):
        obj=driver(name)();record.append(obj)
        return obj
    r=rollout(s,construct)
    return r,record[0]
def response(r,twin):
    t=r.s['pulses'][0][0]
    blank=dict(roll_open_deg=None,early_arm_deg=None,late_arm_deg=None,shoulder_peak_deg=None,hand_error_s=None,arm_speed=None,late_cadence=None,early_peak_deg=None)
    if r.fall or twin.fall or min(r.n,twin.n)<t+68:return blank
    early=slice(t+1,t+31);late=slice(t+46,t+69)
    z=np.degrees(r.q[:,22:]-twin.q[:,22:])
    # Actual shoulder abduction around the local roll axis. Raising one arm
    # while dropping the other need not increase this symmetric measure.
    opening=(z[early,1]-z[early,8])/2.
    blank.update(roll_open_deg=float(opening.max()),early_arm_deg=float(np.sqrt(np.mean(z[early]**2))),
              late_arm_deg=float(np.sqrt(np.mean(z[late]**2))),shoulder_peak_deg=float(np.max(np.abs(z[early][:,[0,1,7,8]]))),
              arm_speed=float(np.sqrt(np.mean(r.u[early,21:]**2))),early_peak_deg=float(np.rad2deg(r.t[early,4].max())))
    ok=np.sqrt(np.mean(z[t+12:t+81]**2,axis=1))<3.
    match=np.flatnonzero(np.convolve(ok.astype(int),np.ones(11,int),mode='valid')==11)
    if len(match):blank['hand_error_s']=float((match[0]+22)*DT)
    events=landing_events(r)
    a=[i for i,side in events if t+38<=i<=r.s['b']]
    if len(a)>2:blank['late_cadence']=float(60./(np.mean(np.diff(a))*DT))
    return blank
def measure(task):
    group,kind,s,name=task
    r,c=single(s,name)
    m=dict(human_score(r),**support(r),**hand_stats(r),suite=group,category=kind,family=name,hash=fingerprint(r))
    if hasattr(c,'decisions'):
        m.update(plans=len(c.decisions),plan_times=c.plan_ms,skills=[c.menu[k][0] for _,_,k,_ in c.decisions],
            choices=[[int(j),int(t),int(k)] for j,t,k,_ in c.decisions])
    if s['pulses']:
        twin,base=single(no_push(s),name)
        m.update(assess(r,twin))
        m.update(response(r,twin))
        m.update(twin_hash=fingerprint(twin),twin_alive=int(not twin.fall),twin_n=twin.n,twin_plans=len(getattr(base,'decisions',[])))
    return m
def evaluate(workers,ablate):
    seal()
    specs=load(DEST/'specs.json')
    filename='variants' if ablate else 'episodes'
    backlog=[]
    if ablate:
        backlog=[(g,c,s,k) for g,c,s in specs if g in ('push','brake') for k in ('student','no_arms')]
    else:
        backlog=[(g,c,s,k) for g,c,s in specs for k in NAMES if g!='history' or k=='p111']
    start=time.perf_counter();part=DEST/(filename+'.jsonl')
    records=[json.loads(v) for v in part.read_text(encoding='utf8').splitlines()] if part.exists() else []
    for (g,c,s,k),r in zip(backlog,records):assert k==r['family'] and s['seed']==r['seed']
    with ProcessPoolExecutor(workers) as pool,part.open('a',encoding='utf8') as fp:
        for rec in pool.map(measure,backlog[len(records):]):
            fp.write(encode(rec)+'\n');fp.flush();records.append(rec)
            if len(records)%42==0:print(len(records),'/',len(backlog),round(time.perf_counter()-start,2),flush=True)
    if not ablate:
        history={(r['seed'],r['family']):r for r in load(TEST/'episodes.json')}
        done={(r['seed'],r['family']):r for r in records}
        records=[dict(history[s['seed'],k],suite=g,category=c) if g=='history' and k!='p111' else done[s['seed'],k]
                 for g,c,s in specs for k in NAMES]
    assert len(records)==(224 if ablate else 771)
    save(DEST/(filename+'.json'),records)
    with (DEST/(filename+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        keys=list(dict.fromkeys(k for row in records for k in row))
        wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader();wr.writerows(records)
    for group in dict.fromkeys(x['suite'] for x in records):
        for k in dict.fromkeys(x['family'] for x in records):
            rr=[r for r in records if r['suite']==group and r['family']==k]
            print(group,k,len(rr),[sum(x.get(f) or 0 for x in rr) for f in ('alive','precise','recovered','step_recovered','resumed','same_cue_resumed','step_resumed')])
if __name__=='__main__':evaluate(int(sys.argv[1]),'--ablate' in sys.argv)
