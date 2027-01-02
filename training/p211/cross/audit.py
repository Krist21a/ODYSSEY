"""Reintegrate the entire final combined series using stamped 500 Hz commands only."""
from finalprep import *
import mujoco as mj
def check(row):
    if not row['arrival']:return 0
    src=FINAL5/f"{row['seed']}_{row['condition']}.npz"
    assert a5.sha(src)==row['sha']
    with np.load(src) as z:
        c=json.loads(str(z['scenario']))
        m,d,monitor,*_=b5.config(c)
        ctrl=z['ctrl2'];q=z['qpos'];u=z['qvel'];f=z['contacts2'];v=z['device2'];w=z['power2']
        assert m.nu==29 and m.jnt_type[0]==0 and m.opt.timestep==.002
        assert (len(q)-1)*10==len(ctrl)-1
        np.testing.assert_array_equal(d.qpos,q[0])
        f0=[];p=[];j=[]
        for i in range(1,len(ctrl)):
            d.ctrl[:]=ctrl[i]
            mj.mj_step(m,d);monitor.step(d)
            f0.append((monitor.fd,monitor.fl));p.append((monitor.opened,monitor.power));j.append((monitor.door,monitor.lever))
            if not i%10:
                mj.mj_fwdPosition(m,d)
                if not np.array_equal(d.qpos,q[i//10]) or not np.array_equal(d.qvel,u[i//10]):raise AssertionError((src,i))
        for recorded,replayed in [(f,f0),(w,p),(v,j)]:np.testing.assert_array_equal(recorded[1:],replayed)
        assert bool(monitor.power)==row['power'] and not d.warning.number.any()
    return i
if __name__=='__main__':
    rows=a5.read(FINAL5/'results.json');assert len(rows)==56
    with ProcessPoolExecutor(4) as ex:counts=list(ex.map(check,rows))
    data=dict(episodes=len(rows),recordings=sum(i>0 for i in counts),physics_steps=sum(counts),ledger=a5.sha(FINAL5/'results.json'),mujoco=mj.__version__,script=a5.sha(Path(__file__)))
    print(data);a5.put(FINAL5/'audit.json',data)
