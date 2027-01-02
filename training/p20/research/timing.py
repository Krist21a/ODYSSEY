"""Warm, serial loop timing on three preselected P2.0 holdouts."""
import os,sys,platform,time,datetime,json
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from learn import frozen,episode,read,sha,np,RUN,D,SPEED,mj,put

def moments(a):
    return dict(n=len(a),p50_ms=float(np.median(a)),p99_ms=float(np.percentile(a,99)),maximum_ms=float(a.max()),over_20ms=int(np.sum(a>20.)))
def main():
    E=RUN/'eval'
    cases=read(RUN/'cases.json')['test']
    samples=[2016010,2016011,2016012]
    rows={r['seed']:r for r in read(E/'results.json') if r['policy']=='learned'}
    model=sha(D/'frozen.npz');assert model==read(E/'protocol.json')['selected']
    details=[];logs=[];data={}
    for seed in samples:
        case=next(s for s in cases if s['seed']==seed)
        path=HERE/f'wall_{seed}.npz'
        assert rows[seed]['speed']==SPEED and case['seed']==seed
        r=episode(case,'p115',SPEED,frozen(),path)
        assert r['hash']==rows[seed]['hash']
        old=E/'traces'/rows[seed]['filename']
        assert sha(old)==rows[seed]['sha256']
        with np.load(path,allow_pickle=False) as z,np.load(old,allow_pickle=False) as b:
            for k in ['qpos','qvel','ctrl','contacts2','power2','device2','fixture_contacts','com','wrists','actuator_force','contact','phase','residual']:
                np.testing.assert_array_equal(z[k],b[k])
            timing=np.column_stack((z['policy_ms'],z['loop_ms']))
            data[str(seed)]=timing
        # First 25 ticks of each episode are the stationary initialization.
        warm=timing[25:]
        logs.append(warm)
        details.append(dict(seed=seed,event_hash=r['hash'],steps=r['steps'],success=r['success'],ctrl=moments(warm[:,0]),cycle=moments(warm[:,1])))
        print(details[-1],flush=True)
    joined=np.concatenate(logs,axis=0)
    whole=np.concatenate(list(data.values()),axis=0)
    result=dict(python=sys.version,mujoco=mj.__version__,numpy=np.__version__,platform=platform.platform(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),model_sha256=model,workers=1,discarded_each=25,episodes=details,
              warm=dict(ctrl=moments(joined[:,0]),cycle=moments(joined[:,1])),all=dict(ctrl=moments(whole[:,0]),cycle=moments(whole[:,1])))
    np.savez_compressed(HERE/'wall_times.npz',**data)
    put(HERE/'timing.json',result)
    print('Serial timing',result['warm'],flush=True)
if __name__=='__main__':main()
