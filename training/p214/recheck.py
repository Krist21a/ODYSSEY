from approach import *
from final214 import run,sha,RUN
if __name__=='__main__':
    a=np.load(HERE/'match.npz')
    *_,cmds,stop=approach(*json.loads(str(a['args'])))
    z=np.load(RUN/'take.npz')
    assert np.array_equal(cmds,a['ctrl']) and np.array_equal(cmds,z['ctrl'][:805])
    run('repeat')
    b=np.load(RUN/'repeat.npz')
    errs={k:float(np.max(np.abs(b[k].astype(float)-z[k].astype(float)))) for k in ('ctrl2','qpos','qvel','device2','contacts2','power2','grip2')}
    assert not any(errs.values())
    r=dict(online_balance_control_ticks=804,exact=True,repeat_max_errors=errs,take=sha(RUN/'take.npz'),baseline=sha(BASE/'take.npz'),balance=sha(T/'p208/run/Balance.npz'))
    (RUN/'repro.json').write_text(json.dumps(r,indent=2));print(r)
