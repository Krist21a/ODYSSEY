"""Audit replay by reconstructing the entire episode from motor commands only."""
from trial212 import *
import hashlib,platform
def check(p):
    with np.load(p) as z:
        c=json.loads(str(z['scenario']));q=z['qpos'];v=z['qvel'];u=z['ctrl2'];f=z['contacts2'];events=z['power2']
        assert len(u)==len(f)==10*(len(q)-1)+1
        m,d,mon,feet,x,y=config(c)
        for i,target in enumerate(u[1:],1):
            d.ctrl[:]=target
            mj.mj_step(m,d);mon.step(d)
            assert f[i,0]==mon.fd and f[i,1]==mon.fl and bool(events[i,1])==bool(mon.power)
            if i%10==0:
                mj.mj_fwdPosition(m,d)
                assert np.array_equal(q[i//10],d.qpos) and np.array_equal(v[i//10],d.qvel)
        assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
        r=json.loads(str(z['result']))
        obs=z['obs'][:1180];est=force212(obs)
        assert np.allclose(pred212(est),r['probabilities'],rtol=1.e-12,atol=1.e-12)
        return dict(seed=c['seed'],condition=c['condition'],samples=len(q),physics_steps=len(f)-1,exact=True,peak=mon.peak_l)
def manifest():
    root=Path(__file__).resolve().parent
    files=[*sorted(root.glob('*.py')),*sorted((D12/'models').glob('*.npz')),D12/'fit.json',D12/'protocol.json',D12/'paired.csv',
           D12/'stress/paired.csv',FIXED,*[root.parent/p for p in ('p203/run/frozen.npz','p116/cabinet.py','p203/locomotion203.py',
           'p210/base210.py','p210/model210.py','p210/sim210.py','p210/dataset.py','p211/collect211.py','p211/trial211.py',
           'p211/learn211.py','p211/guard211.py')],*sorted((root.parent/'p211/run/models').glob('*.npz'))]
    def key(p):
        try:return p.relative_to(root.parent).as_posix()
        except ValueError:return 'p212/run/'+p.relative_to(D12).as_posix()
    put(D12/'provenance.json',dict(platform=platform.platform(),python=sys.version,numpy=np.__version__,mujoco=mj.__version__,
        seed=2521100,gravity=9.81,actuators=29,dt=.002,clock=.02,
        hashes={key(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
if __name__=='__main__':
    result={}
    for stem in ('normal_active','locked_active','ood_active','damping_active','ood_fixed'):
        result[stem]=check(D12/'film'/(stem+'.npz'))
        print(stem,result[stem],flush=True)
    put(D12/'verification.json',result)
    if (D12/'stress/paired.csv').exists():manifest()
