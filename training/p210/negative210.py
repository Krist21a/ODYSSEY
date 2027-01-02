from trial import *
from p116.bench import run
if __name__=='__main__':
    negative={}
    for name in ('none','miss','abort','lever_only','weak','locked'):
        rec=run(name,locked=name=='locked')
        assert not rec['power']
        negative[name]=rec
        print(name,rec['power'],rec['stable'],flush=True)
    put(R/'negatives.json',negative)
    # Sensory isolation test. Mutate an unintegrated data copy only.
    c=nominal(2510200);a=Sim(c,template(c['seed']))
    a.inspect(45,.2);b=a.fork()
    b.d.qpos[36:]=[.3,.7];b.d.qvel[35:]=[5.,13.]
    b.mon.fl=10000.;b.mon.power=True;b.mon.opened=False;b.mon.lever=.75
    b.c=dict(c,condition='changed',locked=True,damping=80.,friction=91.)
    a.observe();b.observe()
    for stage in SCHEDULE:
        np.testing.assert_array_equal(predict(stage,features(a)),predict(stage,features(b)))
    put(R/'leakage.json',dict(ok=True,tests=list(SCHEDULE),force_auxiliary_excluded=True))
