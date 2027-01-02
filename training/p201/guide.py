"""Distance-conditioned step planning over the learned approach, with validation only on development routes."""
from assess201 import *
def plan(c,g,a):
    target,scale,drift,k=a
    v=SPEED
    for _ in range(5):
        cost=g[3]*(v*math.log(v/.139)/(v-.139)-1)
        v=(c['dist']-g[4]+cost)/(target-.5)
    z=g.copy()
    z[9]+=drift
    return z,np.clip(SPEED+scale*(v-SPEED),.355,.415),k
def guided(c,a,variant='full',dest=None,tail=74):
    z,v,k=plan(c,selected(),a)
    return go(c,z,k,variant=variant,speed=float(v),dest=dest,tail=tail)
def test201(job):
    c,i,a=job
    r=guided(c,a)
    return dict(**r,index=i)
def value(r):
    return 750*(not r['success'])+6*r['short']+r['count']+r['jerk']+16*r['lat_acc']+9*abs(.68-r['lead'])+65*r['position_error']+.1*r['slip_mm']+.4*r['arm_jerk']
if __name__=='__main__':
    spec=read(RUN/'cases.json')
    opts=[[6.55,0,0,0],[6.55,1,.16,0],[6.47,1,.18,0],[6.59,.82,.12,.92],[6.54,1,.16,.9],[6.58,1,.14,0],[6.55,.7,.14,0]]
    pairs=spec['train']+spec['tune']
    rows=[]
    with ProcessPoolExecutor(7) as pool:
        jobs=[(c,i,a) for c in pairs for i,a in enumerate(opts)]
        for r in pool.map(test201,jobs):
            rows.append(r)
            if len(rows)%7==0:print('scored',len(rows),flush=True)
    score=[]
    for i,a in enumerate(opts):
        rr=[r for r in rows if r['index']==i]
        v=np.mean([value(r) for r in rr])
        print(i,sum(r['success'] for r in rr),round(v,1),np.median([[r[k] for k in ['lead','short','jerk','lat_acc','position_error','step_cm','slip_mm']] for r in rr],axis=0).round(3),flush=True)
        score.append(v)
    put(OUT/'plan.json',dict(choices=opts,selected=opts[np.argmin(score)],scores=score,rows=rows))
