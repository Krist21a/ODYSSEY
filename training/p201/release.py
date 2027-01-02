"""Predeclare an untouched test group and save every full rollout."""
from guide import *
G=OUT/'release'
def protocol():
    spec=read(RUN/'cases.json')
    cases=[scenario(2073100+i,'regular') for i in range(16)]
    c0=case_list()[-1]
    jobs=[(c,name) for name in ('final','P20','blind','fusion') for c in cases]+[(c0,'final'),(c0,'P20')]
    jobs.extend((c,'final') for c in spec['negative']+spec['hard'])
    return dict(jobs=jobs,inputs=inputs(),release={f:sha(P/f) for f in ['settle.py','guide.py','release.py','run/plan.json','run/fit/selected.npz']},screen=read(OUT/'plan.json')['selected'],film='2016010, previous film seed. Compare from identical initial state to 18.16 seconds.')
def job(item):
    c,n=item
    path=G/'traces'/f"{c['seed']}_{n}.npz"
    if n=='P20':
        r=session.episode(c,'p115',SPEED,frozen(),path)
        with np.load(path) as a:r.update(metrics(a,r))
    elif n=='fusion':r=go(c,selected(),0.,dest=path)
    else:
        params=read(G/'protocol.json')['screen']
        r=guided(c,params,variant='blind' if n=='blind' else 'full',dest=path)
    return dict(tag=n,trace=path.name,sha=sha(path),**r)
def release():
    G.mkdir(exist_ok=True,parents=True)
    spec=protocol()
    put(G/'protocol.json',spec)
    data=[]
    with ProcessPoolExecutor(7) as pool:
        for r in pool.map(job,spec['jobs']):
            data.append(r)
            if not r['success']:brief(r)
            if len(data)%8==0:print('done',len(data),flush=True)
            put(G/'results.json',data)
    old,new=[next(r for r in data if r['group']=='film' and r['tag']==n) for n in ('P20','final')]
    assert old['hash']==read(HERE/'film/take.json')['selection']['hash']
    assert new['success'] and new['steps']<=old['steps']
    c=case_list()[-1]
    res=guided(c,spec['screen'],dest=G/'movie.npz',tail=74+old['steps']-new['steps'])
    assert res['steps']==old['steps']
    with np.load(G/'movie.npz') as a,np.load(G/'traces'/new['trace']) as b:
        for field in ('qpos','qvel','ctrl','contact','com','device2','power2','phase','signals'):
            np.testing.assert_array_equal(a[field][:len(b[field])],b[field])
    put(G/'movie.json',dict(result=res,sha256=sha(G/'movie.npz'),old=old,new=new,source=sha(G/'protocol.json')))
    print('movie',res['steps'],new['lead'],new['power_on'],flush=True)
if __name__=='__main__':release()
