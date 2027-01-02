"""Independent evaluation and continuous movie recording, new seeds specified in common203."""
from train203 import *
def policy():
    with np.load(CP) as cp,np.load(Z/'selected.npz') as a:
        assert json.loads(str(cp['sources']))==signature() and str(a['source'])==sha(CP)
        with np.load(Z/'frozen.npz') as config:
            dev=read(Z/'pace.json')
            assert dev['checkpoint']==sha(Z/'selected.npz') and str(config['source'])==sha(Z/'pace.json')
            assert np.argmin(dev['scores'])==int(config['index'])
            np.testing.assert_array_equal(config['params'],dev['candidates'][int(config['index'])])
            return config['params']
def movie(p):
    c=case_list()[-1]
    r=run203(c,p,dest=Z/'take.npz')
    brief(r)
    print({key:r[key] for key in ('cruise','step_cm','steady_cm','reversal','sway_cm','stagger','endgap','lead','waist','front','slip_mm','extra')},flush=True)
    print(r['steps_log'],flush=True)
    assert r['success'] and r['steps']<=908
    long=run203(c,p,dest=Z/'movie.npz',tail=982-r['steps'])
    assert long['steps']==908 and long['success']
    with np.load(Z/'movie.npz') as a,np.load(Z/'take.npz') as b,np.load(A/'movie.npz') as old:
        for field in ('qpos','qvel','ctrl','contact','com','device2','power2','phase','signals','contacts2'):
            np.testing.assert_array_equal(a[field][:len(b[field])],b[field])
        for field in ('time','scenario'):np.testing.assert_array_equal(a[field],old[field])
        for field in ('qpos','qvel'):np.testing.assert_array_equal(a[field][0],old[field][0])
    put(Z/'movie.json',dict(result=long,nominal=r,sha256=sha(Z/'movie.npz'),params=p,policy=sha(Z/'frozen.npz')))
    print('READY',long['hash'],flush=True)
def evaluate(c):
    path=E3/'traces'/f"{c['seed']}_P203.npz"
    r=run203(c,policy(),dest=path)
    return dict(tag='P203',trace=path.name,sha=sha(path),**r)
def release():
    old=read(RUN/'cases.json')
    cases=regular()+old['negative']+old['hard']
    p=policy()
    put(E3/'protocol.json',dict(cases=cases,params=p,controller=signature(),policy=sha(Z/'frozen.npz'),driver=sha(Path(__file__))))
    movie(p)
    data=[]
    with ProcessPoolExecutor(7) as ex:
        for r in ex.map(evaluate,cases):
            data.append(r)
            if not r['success'] and r['group']!='negative':brief(r)
            if len(data)%8==0:print('traces',len(data),flush=True)
            put(E3/'results.json',data)
    reg=data[:16];print(sum(r['success'] for r in reg),[(k,round(np.median([r[k] or 0 for r in reg]),3)) for k in ('cruise','step_cm','steady_cm','late','extra','sway_cm','reversal','lead','stagger','endgap','jerk','slip_mm','position_error','waist','front')])
if __name__=='__main__':release()
