"""Fresh perturbation suite. None of the perturbation labels enters a neural network."""
from trial212 import *
from p116.bench import run as benchrun
def pressure(c):
    p=D12/'stress'/(key212(c)+'.json')
    if p.exists():return p.name
    root=Task(c);root.begin();out={}
    for mode in ('clean','noise','delay','shuffled','masked'):
        a=root.fork();a.second('active',mode);a.finish();out[mode]=a.result()
    sign=1 if c['seed']%2==0 else -1
    shifted=dict(c,dist=c['dist']+.006*sign,side=c['side']-.012*sign)
    out['translated']=run212(shifted)
    a=root.fork()
    # Copy the model before any change, no changes to qpos, qvel, controls or monitor state.
    a.m=copy.copy(a.m);a.mon.m=a.m
    if not c['locked']:
        a.m.dof_damping[-1]*=1.85;a.m.dof_frictionloss[-1]*=1.85
    a.second('active','clean');a.finish();out['jump']=a.result()
    put(p,dict(case=c,methods=out,shifted=shifted))
    return key212(c)
def leakcheck():
    c=next(conditions('dev'));a=Task(c);a.begin();b=a.fork()
    b.c=dict(c,seed=-1,damping=80.,friction=900.,condition='wrong',locked=True)
    # Keep the physics intact, falsify monitor output and scenario metadata.
    class Decoy:
        fl=999.;fd=-900.;lever=2.;door=-1.;power=True;opened=False;peak_l=999.
        def step(self,d):pass
    b.mon=Decoy()
    for task in (a,b):
        task.second('active','clean');task.finish()
    for k in ('action','prob','stage','rate','braking_tick'):
        assert a.decision[k]==b.decision[k]
    np.testing.assert_array_equal(a.command2,b.command2)
    np.testing.assert_array_equal(a.d.qpos,b.d.qpos)
    np.testing.assert_array_equal([r[2] for r in a.rows],[r[2] for r in b.rows])
    put(D12/'leakcheck.json',dict(method='active',seed=c['seed'],exact=True,controls=len(a.rows)-1,
          perturbed='all monitor outputs from decision onward plus condition, resistance, lock, seed'))
if __name__=='__main__':
    jobs212(pressure,[c for c in conditions('stress') if c['seed']<2532403],int(sys.argv[1]) if len(sys.argv)>1 else 6,'stress')
    leakcheck()
    checks={}
    for k in ('none','miss','abort','lever_only','weak','locked'):
        r=benchrun(k,locked=k=='locked');assert not r['power'];checks[k]=r
    put(D12/'negatives.json',checks)
