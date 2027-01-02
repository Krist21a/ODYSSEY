"""Replay each release recording. Check assignment and rollout consistency without invoking its policy."""
from pathlib import Path
import os,sys,json,hashlib,time
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent
T=HERE.parents[1]
E=HERE.parent/'run/eval'
sys.path.insert(0,str(T))
from p20.arm.audit import audit,digest
def js(p):return json.loads(p.read_text('utf8'))
def check(job):
    r,s=job
    trace=E/'traces'/r['filename']
    assert digest(trace)==r['sha256']
    with np.load(trace,allow_pickle=False) as z:
        assert json.loads(str(z['scenario']))==s
        a=json.loads(str(z['result']))
        assert all(r[k]==v for k,v in a.items())
        assert str(z['policy'])==r['family']
        assert len(z['time2'])==10*r['steps']+1
        if r['operation_start'] is not None:
            i=round(r['operation_start']/.02);q=z['qpos'][i]
            x,y=q[:2]
            error=float(np.hypot(x-s['dist'],y-s['side']))
            assert abs(error-r['position_error'])<1e-12
            a,b,c,d=q[3:7]
            heading=np.arctan2(2*(a*d+b*c),1.-2.*(c*c+d*d))
            tilt=2*np.arcsin(min(1.,np.hypot(b,c)))
            speed=np.linalg.norm(z['qvel'][i,:2])
            arrival=error<.060 and abs(heading)<.18 and tilt<.15 and speed<.10
            assert arrival==r['arrival']
        else:arrival=False
    z=audit(trace)
    success=bool(arrival and z['power'] and z['opened'] and z['stable'] and z['cleared'] and r['done'] and r['duration']-r['end_sec']>=1.)
    assert success==r['success']
    return dict(tag=r['policy'],group=r['group'],arrival=bool(arrival),success=success,**z)
def main():
    protocol=js(E/'protocol.json')
    specs=js(E.parent/'cases.json')
    sets=[{s['seed'] for s in rows} for rows in specs.values()]
    assert len(set.union(*sets))==sum(map(len,sets))
    lookup={s['seed']:s for ss in specs.values() for s in ss}
    rows=js(E/'results.json')
    assert len(rows)==len(protocol['trials'])==62
    by_seed={}
    for r,p in zip(rows,protocol['trials']):
        assert [r['seed'],r['policy']]==p
        assert r['speed']==protocol['configured_speed']
        if r['group']=='test':
            by_seed.setdefault(r['seed'],set()).add(r['policy'])
    assert len(by_seed)==16 and all(v=={'legacy','base','learned'} for v in by_seed.values())
    for k,v in protocol['hashes'].items():assert digest(T/k)==v,k
    assert protocol['selected']==digest(E.parent/'fit/frozen.npz')
    records=[];tic=time.perf_counter()
    with ProcessPoolExecutor(2) as workers:
        for a in workers.map(check,[(r,lookup[r['seed']]) for r in rows]):
            records.append(a)
            if len(records)%10==0:print(len(records),'replays',round(time.perf_counter()-tic,1),'s',flush=True)
    d=dict(verified=len(records),pair_sets=len(by_seed),steps=sum(r['ctrl_steps'] for r in records),substeps=sum(r['substeps'] for r in records),
           fixture_contact_rows=sum(r['fixture_contact_rows'] for r in records),prefix_inputs_identical=True,
           protocol=digest(E/'protocol.json'),source=digest(E/'results.json'),recordings=records)
    # Before arm activation, learned and base are the same p115 and must match exactly.
    for seed in by_seed:
        with np.load(E/'traces'/f'{seed}_learned.npz') as z, np.load(E/'traces'/f'{seed}_base.npz') as w:
            j=round(json.loads(str(z['result']))['operation_start']/.02)+1
            for k in ('qpos','qvel','ctrl','commands','contact','wrists','feet'):
                np.testing.assert_array_equal(z[k][:j],w[k][:j])
    (HERE/'replays.json').write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print({k:v for k,v in d.items() if k!='recordings'})
if __name__=='__main__':main()
