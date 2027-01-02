"""Replay every held-out trace in MuJoCo and validate all exported states and controls."""
from evaluate17 import *
import tempfile
def check(req):
    group,s,pols=req
    shared=None;reports=[]
    cmd,pulse=plan(s)
    e=environment(s['terrain'])
    for key in pols:
        path=OUT/'traces'/f"{group}_{s['seed']}_{key}.npz"
        mod,w=MODELS[key]
        with tempfile.TemporaryDirectory(dir=RUN,prefix='qa_') as scratch:
            dst=Path(scratch)/'fresh.npz'
            run=rollout(s,mod,params(w),dst)
            d=stats(run,s)
            with np.load(path,allow_pickle=False) as z,np.load(dst,allow_pickle=False) as f:
                assert set(z.files)==set(f.files)
                for n in z.files:
                    assert np.array_equal(f[n],z[n]),(path,n)
                d0=z['qpos'][0].tobytes()+z['qvel'][0].tobytes()
                if shared is None:shared=d0
                assert shared==d0
                assert (bool(z['terminated'])!=bool(z['truncated']))
                num=len(z['time'])
                assert num==d['n']+1 and np.array_equal(cmd[:num],z['cmd']) and np.array_equal(pulse[:num],z['push'])
                assert json.loads(str(z['scenario']))==s
                cc=z['contact_geom']
                stat=np.any(cc<getattr(e,'floor_count',1),axis=1)
                foot=np.isin(cc,e._feet.ravel()).any(1)
                use=stat&foot
                assert use.any() and np.allclose(z['contact_mu'][use],s['mu'],atol=1e-10,rtol=0.)
                assert np.all(np.isfinite(z['ctrl'])) and np.all(np.isfinite(z['qpos']))
                for a,impulse,deg in s['pulses']:
                    if a+5<num:
                        assert abs(np.linalg.norm(z['push'][a+1:a+6].sum(0))*DT-impulse)<1e-8
                reports.append((key,d))
    return group,reports
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('part',choices=['motion','field'])
    p.add_argument('--workers',type=int,default=9)
    a=p.parse_args()
    plans=json.loads((OUT/(a.part+'_cases.json')).read_text(encoding='utf8'))
    original=json.loads((OUT/(a.part+'.json')).read_text(encoding='utf8'))
    rows={(d['group'],d['seed'],d['policy']):d for d in original}
    assert len(original)==len(rows)
    assert plans==json.loads(encode(list(trials() if a.part=='motion' else outdoor())))
    n=0;steps=0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,(g,results) in enumerate(pool.map(check,plans)):
            for policy,d in results:
                old=rows[g,d['seed'],policy]
                assert d=={k:old[k] for k in d}
                n+=1;steps+=d['n']
            if i%30==29:print(i+1,'/',len(plans),flush=True)
    assert n==len(rows)
    summary=dict(sets=len(plans),episodes=n,control_steps=steps,per_npz_array_equality=True,
                 matched_initial_states=True,foot_contact_friction_checked=True,integrated_forces_checked=True,
                 metrics_identical=True,mujoco=mj.__version__)
    (OUT/('audit_'+a.part+'.json')).write_text(encode(summary),encoding='utf8')
    print(summary)
