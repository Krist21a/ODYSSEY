"""Repeat just the calibrated single case, retaining the original movie data."""
import join,dock
from layout import *
root=F/'repeat'
if __name__=='__main__':
    for name in ['attempts','docking']:(root/name).mkdir(parents=True,exist_ok=True)
    join.F=dock.F=root
    a=join.trial((2188005,'Balance',5.15))
    b=dock.job((root/'attempts'/(a['key']+'.npz'),.049,-.022))
    assert b['ok'],b
    with np.load(F/'take.npz') as old,np.load(root/'docking'/(b['key']+'.npz')) as new:
        fields=['ctrl','ctrl2','qpos','qvel','contacts2','device2','power2','obs','phase','time2']
        matches={k:bool(np.array_equal(old[k],new[k])) for k in fields}
        print(b['key'],matches)
        report=dict(comparison=matches,case=b['key'],handoff=b['handoff'],new=b,source=sha(F/'take.npz'))
        save(F/'reproduction.json',report)
        assert all(matches.values())
