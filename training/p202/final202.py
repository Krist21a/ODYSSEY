"""Final holdout after the width change. The first test set is NOT reused for validation."""
from hold202 import *
from suite202 import spec
B=A/'traces'
def dispatch(item):
    c,n,g=item
    path=B/f"{c['seed']}_{n}.npz"
    if n=='P20':r=session.episode(c,'p115',SPEED,frozen(),path)
    elif n=='P201':r=guided(c,read(OUT/'plan.json')['selected'],dest=path)
    elif n=='release':r=corrected(c,g,dest=path)
    else:r=drive(c,np.load(Q/'selected.npz')['params'],dest=path)
    with np.load(path) as a:r.update(metrics(a,r));enrich(a,r)
    return dict(tag=n,trace=path.name,sha=sha(path),**r)
def movie(g):
    c=case_list()[-1];short=corrected(c,g)
    brief(short)
    assert short['success'] and short['steps']<=908
    long=corrected(c,g,dest=A/'movie.npz',tail=982-short['steps'])
    assert long['success'] and long['steps']==908
    with np.load(A/'movie.npz') as a,np.load(Q/'movie.npz') as b:
        upto=round((long['approach_done']+.48)/.02)
        for k in ('qpos','qvel','ctrl','com','contact'):
            np.testing.assert_array_equal(a[k][:upto],b[k][:upto])
    put(A/'movie.json',dict(result=long,nominal=short,sha256=sha(A/'movie.npz'),gain=g))
    print('movie ready',short['slip_mm'],flush=True)
def main():
    cfg=read(A/'calibration.json');g=cfg['chosen']
    assert sha(H/'hold202.py')==cfg['policy'] and sha(Q/'selected.npz')==cfg['upstream']
    cases=[scenario(i,'regular') for i in range(2097200,2097216)]
    jobs=[(c,n,g) for c in cases for n in ('P20','P201','base','release')]+[(c,'release',g) for c in spec()[1]]
    put(A/'protocol.json',dict(jobs=jobs,source=sha(A/'calibration.json'),loop=sha(H/'motor202.py'),driver=sha(Path(__file__))))
    movie(g)
    rows=[]
    with ProcessPoolExecutor(7) as ex:
        for r in ex.map(dispatch,jobs):
            rows.append(r)
            if not r['success'] and r['group']!='negative':brief(r)
            if len(rows)%8==0:print(len(rows),flush=True)
            put(A/'results.json',rows)
    for tag in ('P20','P201','base','release'):
        rr=[r for r in rows if r['group']=='regular' and r['tag']==tag]
        print(tag,sum(r['success'] for r in rr),np.median([[r[k] for k in ('extra','sway_cm','lat_acc','lead','jerk','slip_mm','position_error')] for r in rr],axis=0))
if __name__=='__main__':main()
