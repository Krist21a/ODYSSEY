"""Re-run the canonical P2.0 take without stopping physics early."""
from suite202 import *
from train202 import signature,CP
def take():
    c=case_list()[-1]
    with np.load(CP) as cp, np.load(Q/'selected.npz') as f:
        assert signature()==json.loads(str(cp['sources'])) and sha(CP)==str(f['source'])
        p=f['params']
    r=drive(c,p,dest=Q/'take.npz')
    brief(r)
    print(r['steps_log'][-5:],r['sway_cm'],r['lead'])
    assert r['success'] and r['steps']<=908
    long=drive(c,p,dest=Q/'movie.npz',tail=982-r['steps'])
    assert long['steps']==908 and long['success']
    with np.load(Q/'movie.npz') as a,np.load(Q/'take.npz') as b,np.load(OUT/'release/movie.npz') as prev:
        for field in ('qpos','qvel','ctrl','contact','com','device2','power2','phase','signals','contacts2'):
            np.testing.assert_array_equal(a[field][:len(b[field])],b[field])
        assert str(a['scenario'])==str(prev['scenario'])
        np.testing.assert_array_equal(a['time'],prev['time'])
    put(Q/'movie.json',dict(result=long,nominal=r,sha256=sha(Q/'movie.npz'),policy=sha(Q/'selected.npz')))
    print('READY',long['hash'],flush=True)
if __name__=='__main__':take()
