"""Development-only modal perturbation on the unmodified match0 policy."""
from pathlib import Path
import sys,math,os,json
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='1'
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'p207'))
from core207 import case,world,reset,State,Brain,load,smooth,SC,tick,fail,put,np
from style208 import Style,descriptor

def probe(m,feet,br,metric,seed,z):
    c=case(seed);d=reset(m,feet,c);s=State(c)
    arm,yaw,hip,roll=z
    q=d.qpos;u=d.qvel
    js=[];yvals=[];p=[];xy=[]
    for i in range(790):
        x=s.sense(q,u,d.ctrl,i);mu,k=br.predict(br.features(x))
        g=smooth((i-52)/52)*smooth((c['dist']-q[0]-.32)/.61)
        sn=math.sin(s.p)*g;cs=math.cos(s.p)*g
        a=np.zeros(29)
        a[15]=arm*(-.035*sn+.03*cs);a[22]=-a[15]
        a[18]=arm*(-.004*sn+.023*cs);a[25]=-a[18]
        a[12]=yaw*.012*(sn+cs)
        a[2]=a[8]=hip*.004*(sn-cs)
        a[1]=a[7]=roll*.003*(sn+cs)
        a[5]=a[11]=-a[1]
        p.append(s.p);s.tick(i,k)
        tick(m,d,mu+a/SC,s.r)
        js.append(q[7:36].copy());yvals.append(q[1]);xy.append(q[0])
        if fail(q) or (s.stop>=0 and i-s.stop>=105):break
    end=max(105,s.stop-80) if s.stop>=0 else i
    sl=slice(105,end)
    qj=np.array(js)[sl];ph=np.array(p)[sl]
    err=np.hypot(q[0]-c['dist'],q[1]-c['side'])
    row=dict(seed=seed,z=z,fall=fail(q),end_position_error=float(err),travel=q[0],steps=i+1)
    if len(qj)>50:
        mat=np.column_stack([np.sin(ph),np.cos(ph),np.ones_like(ph)])
        ab=np.linalg.lstsq(mat,descriptor(qj),rcond=None)[0][:2]
        row.update(style=metric.score(qj)[17:].mean(),speed=np.ptp(xy[sl])/((len(qj)-1)*.02),
          shoulder_amplitude=np.hypot(*ab[:,8]),shoulder_offset=float(np.degrees(np.arctan2(ab[1,8],ab[0,8]))),
          waist_amplitude=np.hypot(*ab[:,5]),hip_roll=np.hypot(*ab[:,3]),ankle_roll=np.hypot(*ab[:,4]),
          lateral_std=np.std(yvals[sl]))
    return row

if __name__=='__main__':
    m,feet=world();policy=Brain(load('match0'));metric=Style()
    results=[]
    for seed in (2180000,2180001):
        for z in ((0,0,0,0),(1,0,0,0),(1,1,0,0),(1,1,1,0),(1,1,1,1),(1,1,1,-1),(1.75,1,1,0),
                  (.2,.2,.2,0),(.2,.2,.2,-.2),(.3,0,0,-.3),(.5,.3,.3,-.75),(.5,.3,.3,-1.25),
                  (.65,.5,.5,-1.5),(1,1,1,-2.5),(.3,.2,.2,-.55),(.9,.4,.4,-1.75)):
            r=probe(m,feet,policy,metric,seed,z)
            print(r,flush=True);results.append(r)
    put(D/'probe.json',results)
