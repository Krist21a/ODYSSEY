"""Counterfactual terminal rollouts starting from the *same* on-policy state."""
from pathlib import Path
import sys,copy,os
for k in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import numpy as np
from functools import lru_cache
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[1]/'p207'))
from core207 import *
@lru_cache(None)
def scene():return world()
@lru_cache(None)
def net(tag):return Brain(load(tag))
def advance(d,m,st,br,i):
    x=st.sense(d.qpos,d.qvel,d.ctrl,i)
    a,r=br.predict(br.features(x));st.tick(i,r);tick(m,d,a,st.r)
    mj.mj_fwdPosition(m,d)
def observe(m,feet,d,floor):
    q=d.qpos;touch=d.contact.geom
    mask=np.zeros(m.ngeom,bool)
    mask[touch[touch[:,0]==floor,1]]=True;mask[touch[touch[:,1]==floor,0]]=True
    return [*q[:2],np.linalg.norm(d.qvel[:2]),heading(q),tilt(q),*d.subtree_com[1,:2],int(mask[feet].any(1).all()),d.qvel[0],d.qvel[1],*mask[feet].any(1)]
def finish(d,m,feet,c,st,br,i,trail,force=False):
    if force:st.stop=i
    floor=m.geom('floor').id
    stop=i;frozen_decel=0
    for j in range(i,i+150):
        advance(d,m,st,br,j)
        trail.append(observe(m,feet,d,floor))
        if fail(d.qpos) or (st.stop>=0 and j>=st.stop+105): break
    stop=st.stop if st.stop>=0 else i
    a=np.array(trail); x,y,v,h,t,cx,cy,s,vx,vy,ll,rr=a.T
    dist=np.hypot(c['dist']-x,c['side']-y);ok=(dist<.06)&(abs(h)<.18)&(t<.15)&(v<.10)
    stable=bool(len(t)>50 and max(t[-50:])<.15 and s[-50:].mean()>=.96 and v[-50:].max()<.085 and not fail(d.qpos))
    k=stop-i+len(trail)-(j-i+1)-1
    window=slice(k-4,k+53)
    sway=np.ptp(cy[window])*100
    back=np.max(np.maximum.accumulate(x[window])-x[window])*1000
    post=np.array([ll,rr])[:,k:k+55]
    secondary=sum(1 for arm in post for idx in range(4,len(arm)-3) if arm[idx:idx+4].sum()==0 and arm[idx-4:idx].sum()==4)
    return dict(ok=bool(stable and ok[k:].any()),strict=bool(stable and ok[-1]),stable=stable,fall=fail(d.qpos),miss=dist[-1]*100,dx=(x[-1]-c['dist'])*100,dy=(y[-1]-c['side'])*100,stop_room=(c['dist']-x[k])*100,sway=sway,back=back,unload=secondary,
                duration=.02*(j+1),sx=np.mean(np.abs(vx[k+4:k+20])),sy=np.mean(np.abs(vy[k+4:k+20])),approach=.02*stop)
def sample(c,br,m,feet):
    d=reset(m,feet,c);st=State(c);floor=m.geom('floor').id;trail=[];states=[]
    for i in range(900):
        left=c['dist']-d.qpos[0]
        trail.append(observe(m,feet,d,floor))
        if left<.077:
            states.append((copy.copy(d),copy.deepcopy(st),i,trail[-24:]))
            if left<.007 or len(states)>25:break
        if fail(d.qpos):break
        if left<.034:st.stop=i+1_000_000
        advance(d,m,st,br,i)
    trials=[]
    for a,b,idx,tr in states:
        p=b.p% (2*np.pi)
        sg=-1 if b.r else 1
        r=dict(p=p,vx=b.lp[0],vy=b.lp[1],yerr=sg*(c['side']-a.qpos[1]))
        r.update(finish(a,m,feet,c,b,br,idx,tr,True));trials.append(r)
    return trials
def go(job):
    tag,c=job;m,feet=scene();br=net(tag)
    return dict(case=c,rows=sample(c,br,m,feet))
if __name__=='__main__':
    tag=sys.argv[1];n=int(sys.argv[2]);rows=[]
    jobs=[(tag,case(2183000+i,[.405,.405,.405,.38,.426][i//2%5],3.+.109*(i%11))) for i in range(n)]
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(go,jobs):
            rows.append(r)
            if len(rows)%8==0: print(len(rows),sum(len(z['rows']) for z in rows));put(H/f'probe_{tag}.json',rows)
    put(H/f'probe_{tag}.json',rows)
