"""Verify attached robot samples, sensor exclusion and controller provenance."""
from trial211 import *
import hashlib,platform
def verify_file(path):
    with np.load(path) as z:
        c=json.loads(str(z['scenario']));u=z['ctrl2'];q=z['qpos'];v=z['qvel']
        m,d,mon,feet,x,y=config(c)
        assert len(u)==len(z['time2'])==10*(len(q)-1)+1
        h=z['proprio2'][:len(z['history_ref'])];ref=z['history_ref']
        f=score211(h,ref)
        h[:,:7]=np.nan;ref[:,:7]=-1.e8
        np.testing.assert_array_equal(f,score211(h,ref))
        assert abs(float(z['prob'])-(1-f[4]))<1.e-10
        loads=z['contacts2'];power=z['power2']
        for i,cmd in enumerate(u[1:],1):
            d.ctrl[:]=cmd;mj.mj_step(m,d);mon.step(d)
            assert loads[i,0]==mon.fd and loads[i,1]==mon.fl and mon.power==power[i,1]
            if i%10==0:
                mj.mj_fwdPosition(m,d)
                assert np.array_equal(q[i//10],d.qpos) and np.array_equal(v[i//10],d.qvel)
        assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
        return dict(frames=len(q),ticks=len(u)-1,proprio_only_decision=True,exact=True,peak=mon.peak_l)
def integrity():
    root=Path(__file__).resolve().parent
    files=[*sorted(root.glob('*.py')),*sorted((OUT211/'models').glob('*.npz')),*sorted((OUT211/'template').glob('*.npz')),
           OUT211/'split.json',OUT211/'guard/protocol.json',OUT211/'paired.csv',OUT211/'guard/paired.csv',
           *[root.parent/p for p in ('p210/model210.py','p210/trial.py','p210/sim210.py','p210/base210.py','p210/dataset.py','p116/cabinet.py','p203/run/frozen.npz','p203/locomotion203.py')],
           *sorted((root.parent/'p210/run/models').glob('*.npz'))]
    def label(p):
        try:return p.relative_to(root.parent).as_posix()
        except ValueError:return 'p211/run/'+p.relative_to(OUT211).as_posix()
    put(OUT211/'provenance.json',dict(python=sys.version,platform=platform.platform(),mujoco=mj.__version__,numpy=np.__version__,
        actuator_count=29,step=.002,control=.02,reflex=.002,gravity=9.81,sha256={label(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
if __name__=='__main__':
    checks={}
    for name in ['normal_P211','locked_P211','failure_P211','guard_2521310','2521316_locked_no_force']:
        checks[name]=verify_file(OUT211/'film'/(name+'.npz'))
        print(name,checks[name],flush=True)
    put(OUT211/'verification.json',checks)
    integrity()
