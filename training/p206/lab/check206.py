"""Check every trial's outcome and NN activations. Replay a fixed sample of transfer conditions."""
from pathlib import Path
import sys,json,hashlib,time,zipfile
import numpy as np
import mujoco as mj
O=Path(__file__).resolve().parent
T=O.parents[1];RUN=O.parent/'run'
sys.path.insert(0,str(T))
from p202.lab.force import origin,digest
from p203.lab.run203 import write,read,table
from p204.lab.report204 import wilson


def exact(c,z):
    flat=c.get('flat',False)
    m,d,feet,x=origin(dict(c,dist=500.) if flat else c)
    if flat:
        for g in range(m.ngeom):
            if m.geom(g).name.startswith('cab_'):m.geom_contype[g]=m.geom_conaffinity[g]=0
    # Exactly the recorded actuator controls. Check qpos/qvel at every control frame.
    q,v,u=z['qpos'],z['qvel'],z['ctrl']
    assert not m.neq and abs(m.opt.timestep-.002)<1e-12
    for i,cmd in enumerate(u):
        if i:
            d.ctrl[:]=cmd
            mj.mj_step(m,d,nstep=10)
            mj.mj_fwdPosition(m,d)
        assert np.array_equal(q[i],d.qpos) and np.array_equal(v[i],d.qvel),(c['seed'],i)
    assert not d.warning.number.any()
    return 10*(len(u)-1)


def check(job,locked,do_replay=False):
    c,tag,subfolder=job
    path=RUN/subfolder/f"{c['seed']}_{tag}.npz"
    assert zipfile.is_zipfile(path),path
    with np.load(path,allow_pickle=False) as f:
        z=dict(f)
    actual=json.loads(str(z['scenario']));r=json.loads(str(z['result']))
    assert all(actual.get(k)==v for k,v in c.items())
    if tag!='P205':assert all(actual[k]==v for k,v in locked['config'].items() if k not in c)
    assert r['seed']==c['seed']
    assert r['hash']==hashlib.sha256(b''.join(z[k].tobytes() for k in ('qpos','qvel','ctrl','contacts2','device2','power2'))).hexdigest()
    n=r['steps'];u=z['ctrl'];t=z['time'];q=z['qpos'];v=z['qvel']
    assert u.shape==(n+1,29) and np.array_equal(t,np.arange(n+1)*.02)
    assert np.isfinite(q).all() and np.isfinite(v).all() and np.isfinite(u).all()
    neterr=0.
    if tag in ('P206','imit'):
        log=z['nn']
        assert log.shape[1]==56 and np.array_equal(log[:,0],np.arange(len(log)))
        h=np.tanh(np.clip(log[:,1:17],-1.5,1.5)@locked['w']) if tag=='P206' else np.zeros_like(log[:,17:27])
        neterr=np.abs(h-log[:,17:27]).max()
        assert neterr<1e-12
    elif 'nn' in z:assert len(z['nn'])==0
    tilt=2*np.arcsin(np.clip(np.linalg.norm(q[:,4:6],axis=1),0.,1.))
    fall=bool(q[-1,2]<.58 or tilt[-1]>.78)
    support=z['contact'][-50:].any(2).all(1).mean()
    speed=np.linalg.norm(v[-50:,:2],axis=1).max()
    stable=bool(not fall and n>=50 and tilt[-50:].max()<.15 and support>=.96 and speed<.085)
    assert (fall,stable)==(r['fall'],r['stable'])
    arrival=False
    if r['operation_start'] is not None:
        i=round(r['operation_start']/.02);w,x,y,zq=q[i,3:7]
        yaw=np.arctan2(2*(w*zq+x*y),1-2*(y*y+zq*zq))
        dist=np.linalg.norm(q[i,:2]-[c['dist'],c['side']])
        arrival=bool(dist<.06 and tilt[i]<.15 and abs(yaw)<.18 and np.linalg.norm(v[i,:2])<.10)
    assert arrival==r['arrival']
    flat=c.get('flat',False)
    if flat:
        assert not z['power2'].any() and not z['contacts2'].any()
        ok=arrival and stable
    else:
        assert r['power']==bool(z['power2'][-1,1])
        clear=bool(z['contacts2'][-500:].max()<.1 and z['wrists'][-50:,:,0].max()<c['dist']+.285-.055)
        assert clear==r['cleared']
        ok=arrival and stable and clear and r['power'] and r['done'] and t[-1]-r['end_sec']>=1.-1e-8
    assert bool(ok)==r['success']
    s=r['approach_done'];sel=(t>1.)&(t<(s or t[-1])-.75)
    cruise=np.ptp(q[sel,0])/np.ptp(t[sel]) if sel.sum()>1 else None
    if sel.sum()>1:cruise=(q[sel,0][-1]-q[sel,0][0])/np.ptp(t[sel])
    progress=float(q[-1,0]-q[0,0])
    travel=float(q[:,0].max()-q[0,0])
    ct=z['contact'].any(2)
    e=[];ft=z['feet'].mean(2)
    for side in [0,1]:
        for i in np.flatnonzero(ct[1:,side]&~ct[:-1,side])+1:
            if i<4 or ct[i-4:i,side].any() or not sel[i]:continue
            e.append((i,side,100*(ft[i,side,0]-ft[i,1-side,0])))
    e.sort()
    gaps=[k[2] for k in e];periods=[.02*(b[0]-a[0]) for a,b in zip(e,e[1:]) if a[1]!=b[1]]
    count=exact(actual,z) if do_replay else 0
    return dict(seed=c['seed'],tag=tag,folder=subfolder,dist=c['dist'],side=c['side'],request=c.get('request',.448),
       right=bool(c.get('right',False)),arm=not c.get('noarm',False),success=bool(ok),fall=fall,stable=stable,
       power=r['power'],arrival=arrival,steps=n,cruise=cruise,gap_cm=np.median(gaps) if gaps else None,
       cadence=60/np.median(periods) if periods else None,net_m=progress,maximum_m=travel,
       reaches_5cm=bool(travel>=c['dist']-.05),lateral_error_cm=100*(q[-1,1]-c['side']),
       position_error=r['position_error'],duration=t[-1],net_error=neterr,
       start=hashlib.sha256(q[0].tobytes()+v[0].tobytes()).hexdigest(),
       replay_steps=count,path=path.relative_to(T).as_posix(),sha=digest(path),hash=r['hash'])


def run(group):
    choice=read(RUN/'choice.json')
    assert choice['sha']==digest(RUN/'frozen.npz')
    with np.load(RUN/'frozen.npz') as f:
        assert choice['seed']==int(f['seed'])
        choice['w']=f['w'].copy()
    sched=read(RUN/(group+'_protocol.json'))
    ledger=read(RUN/(group+'.json'))
    assert len(ledger)==len(sched)
    out=O/group;out.mkdir(exist_ok=True,parents=True)
    if group=='work':
        full=read(O/'holdout/trials.json')
        verified={(r['seed'],r['tag']):r for r in full}
        assert len(verified)==len(sched)==148
    result=[];visited=set();initial={}
    for row,job in zip(ledger,sched):
        c,tag,folder=job
        key=(tag,c['dist'],c.get('request',0.),c.get('right',False))
        replay=group in ('long','flat','factor') and key not in visited
        visited.add(key)
        x=check(job,choice,replay)
        if group=='work':
            r=verified[x['seed'],tag]
            assert (r['hash'],r['source'],r['success'])==(x['hash'],x['sha'],x['success'])
        assert (x['hash'],x['success'])==(row['hash'],row['success'])
        assert initial.setdefault(c['seed'],x['start'])==x['start']
        result.append(x)
        if len(result)%20==0 or len(result)==len(sched):print(group,len(result),len(sched),flush=True)
    table(out/'checked.csv',result)
    write(out/'checked.json',result)
    write(out/'verification.json',dict(episodes=len(result),reintegrated=sum(r['replay_steps']>0 for r in result) if group!='work' else len(result),
        steps=sum(r['replay_steps'] for r in result) if group!='work' else sum(r['steps']*10 for r in result),
        nn_max_abs=max(r['net_error'] for r in result),protocol=digest(RUN/(group+'_protocol.json')),
        ledger=digest(RUN/(group+'.json')),frozen=choice['sha'],script=digest(Path(__file__))))
    return result


if __name__=='__main__':
    for group in sys.argv[1:]:run(group)
