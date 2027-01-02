"""Paired evaluation on fixed unseen seeds. All physics logs are retained."""
from motor202 import *
U=Q/'test'
def spec():
    s=read(RUN/'cases.json')
    return [scenario(i,'regular') for i in range(2084100,2084116)],s['negative']+s['hard']
def execute(item):
    c,n=item
    path=U/'traces'/f"{c['seed']}_{n}.npz"
    if n=='P20':r=session.episode(c,'p115',SPEED,frozen(),path)
    elif n=='P201':r=guided(c,read(OUT/'plan.json')['selected'],dest=path)
    else:r=drive(c,np.load(Q/'selected.npz')['params'],dest=path)
    with np.load(path) as a:
        r.update(metrics(a,r));enrich(a,r)
    return dict(tag=n,trace=path.name,sha=sha(path),**r)
def run(versions,cpus=7):
    regular,extra=spec()
    U.mkdir(exist_ok=True,parents=True)
    jobs=[(c,n) for c in regular for n in versions]
    if 'P202' in versions:jobs.extend((c,'P202') for c in extra)
    name='_'.join(versions)
    put(U/(name+'_protocol.json'),dict(jobs=jobs,sources=inputs(),gait=sha(F/'selected.npz'),route=sha(OUT/'plan.json'),checkpoint=sha(Q/'selected.npz') if 'P202' in versions else None))
    data=[]
    with ProcessPoolExecutor(cpus) as pool:
        for r in pool.map(execute,jobs):
            data.append(r)
            if not r['success']:brief(r)
            if len(data)%8==0:print('done',len(data),flush=True)
            put(U/(name+'.json'),data)
    for tag in versions:
        rr=[r for r in data if r['tag']==tag and r['group']=='regular']
        print(tag,sum(r['success'] for r in rr),[(k,round(float(np.median([r[k] for r in rr])),3)) for k in ('step_cm','count','short','late','extra','sway_cm','post','lead','lat_acc','jerk','slip_mm','position_error')])
if __name__=='__main__':
    if '--baseline' in sys.argv:run(['P20','P201'],4)
    else:run(['P202'])
