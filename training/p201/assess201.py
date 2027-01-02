"""Independent fixed cases for old, gait-only, trained and component removal tests."""
from settle import *
import session,extension
from p20.arm.audit import audit
from p201.train import inputs,F
E=OUT/'eval'
def selected():
    with np.load(F/'selected.npz') as cp:
        assert json.loads(str(cp['sources']))==inputs()
        return cp['params']
def case_list():
    test=[scenario(2062000+i,'regular') for i in range(16)]
    film=read(RUN/'cases.json')['test'][0].copy();film['group']='film'
    return test+[film]
def one(job):
    c,name,k=job
    dest=E/'traces'/f"{c['seed']}_{name}.npz"
    if name in ('P20','pace'):
        old=session.control
        try:
            session.control=extension.extra_controller
            r=session.episode(c,'advance' if name=='pace' else 'p115',SPEED,frozen(),dest)
        finally:session.control=old
        with np.load(dest) as a:r.update(metrics(a,r))
    else:r=go(c,selected(),k,variant='blind' if name=='blind' else 'full',dest=dest)
    if name=='P20' and c['group']=='film':assert r['hash']==read(HERE/'film/take.json')['selection']['hash']
    return dict(**r,tag=name,k=k,trace=dest.name,sha=sha(dest))
def evalset(tag,jobs):
    E.mkdir(parents=True,exist_ok=True)
    put(E/(tag+'_protocol.json'),dict(jobs=jobs,sources=inputs(),selected=sha(F/'selected.npz'),settle=sha(P/'settle.py'),speed=SPEED,film='original P2.0 film seed 2016010, kept separate'))
    data=[]
    with ProcessPoolExecutor(7) as pool:
        for r in pool.map(one,jobs):
            if not r['success']:brief(r)
            data.append(r)
            if len(data)%8==0:print(tag,len(data),flush=True)
            put(E/(tag+'.json'),data)
    for tag in sorted(set(r['tag'] for r in data)):
        rows=[r for r in data if r['tag']==tag and r['group']=='regular']
        if rows:print(tag,sum(r['success'] for r in rows),[(k,round(float(np.median([x[k] for x in rows])),3)) for k in ('duration','step_cm','short','count','lead','overlap','idle','lat_acc','jerk','arm_jerk','cadence','position_error')])
if __name__=='__main__':
    evalset('main',[(c,n,0.) for n in ['fusion','P20','pace'] for c in case_list()])
