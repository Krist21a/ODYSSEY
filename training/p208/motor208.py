"""Gait synergies gated by motion history, speed tracking, lead foot and distance."""
import sys
from pathlib import Path
D8=Path(__file__).resolve().parent;sys.path[:0]=[str(D8.parent/'p207'),str(D8.parent)]
from core207 import *
from functools import lru_cache

O=D8/'run'
@lru_cache(None)
def plant():return world()
@lru_cache(None)
def style():
    from p208.style.style208 import Style
    return Style()
@lru_cache(None)
def actor(tag):
    return Brain(load('match0') if tag=='match0' else dict(np.load(O/(tag+'.npz'))))
# normalised modal coordinates. Each mode is attenuated before final stance.
def motor(st,x,i,q,z):
    g=smooth((i-52)/52)*smooth((st.c['dist']-q[0]-.32)/.61)
    add=np.zeros(29)
    if not g:return add,0.
    p=st.p;sn=math.sin(p);cs=math.cos(p)
    v=st.c['request'];dv=(st.lp[0]-v)
    # Scale velocity input for cruise changes, without altering task target
    x[20]+=g*(.18*z[1]-.7*dv*z[11])
    amp=g*sn
    drag=g*cs
    stretch=.014*(z[2]*amp+z[3]*drag)
    add[0]=-stretch;add[6]=stretch
    add[4]=stretch;add[10]=-stretch
    # Common-mode abduction shifts support, foot roll counteracts shank tilt.
    roll=.008*g*(z[4]*cs+z[5]*sn)
    add[1]=add[7]=roll
    add[5]=add[11]=-roll
    add[12]=.025*z[6]*amp
    add[15]=.04*z[7]*amp;add[22]=-add[15]
    add[18]=-.045*z[8]*amp;add[25]=-add[18]
    knee=.018*z[9]*drag
    add[3]=knee;add[9]=-knee
    add[0]-=.5*knee;add[6]+=.5*knee
    add[4]-=.5*knee;add[10]+=.5*knee
    add[4]+=.003*z[10]*g;add[10]+=.003*z[10]*g
    # Adaptive propulsion and phase, based on actual body speed and lateral transfer
    rate=g*(-.004*z[0]+.017*dv*z[12]+.025*st.lp[1]*sn*z[13])
    if len(z)>14:
        l=z[14]
        for j,sign in [(15,1.),(22,-1.)]:
            add[j]+=sign*l*(-.035*amp+.03*drag)
            add[j+3]+=sign*l*(-.004*amp+.023*drag)
        add[12]+=l*.012*(amp+drag)
        add[2]+=l*.004*(amp-drag);add[8]+=l*.004*(amp-drag)
    return add/SC,rate
def sim(job):
    from p204.lab.sole import FootMeter
    c,z,tag,styled=job;z=np.array(z);br=Brain(tag) if isinstance(tag,dict) else actor(tag);m,feet=plant();d=reset(m,feet,c)
    st=State(c);meter=FootMeter(m,feet,stride=10);q=d.qpos;u=d.qvel
    log=[];t0=time.perf_counter()
    for i in range(int((c['dist']/.32+5)*50)):
        x=st.sense(q,u,d.ctrl,i);da,dr=motor(st,x,i,q,z)
        mu,k=br.predict(br.features(x));st.tick(i,k+dr);tick(m,d,mu+da,st.r)
        slip,bw,toe,cop,L,H,_=meter.step(d)
        ff=d.geom_xpos[feet,0].mean(1)
        log.append((q[0],q[1],tilt(q),heading(q),math.hypot(*u[:2]),slip,bw,toe,L,H,*ff,*q[7:36]))
        if fail(q) or (st.stop>=0 and i-st.stop>=105):break
    a=np.asarray(log);e=st.stop if st.stop>=0 else len(a);end=max(1,e-72);b=a[min(98,end//2):end]
    v=(b[-1,0]-b[0,0])/(len(b)*.02);down=b[:,8:10]>.07
    events=[]
    for j in [0,1]:
        for h in np.flatnonzero(down[1:,j]&~down[:-1,j])+1:
            if h>=5 and not down[h-5:h,j].any():events.append((h,b[h,10+j]-b[h,11-j],j))
    events.sort();gaps=[s[1] for s in events];times=np.diff([s[0] for s in events])
    spm=3000/np.mean(times) if len(times)>1 else 0.
    gap=float(np.median(gaps)) if gaps else 0.
    std=np.std(gaps) if gaps else .2
    slide=b[:,5].mean()/max(.15,v)
    sway=np.ptp(a[e:,1]) if e<len(a) else .3
    err=math.hypot(q[0]-c['dist'],q[1]-c['side'])
    ok=st.stop>=0 and not fail(q) and max(a[-50:,4])<.085 and err<.06 and abs(heading(q))<.18
    sq=style().score(b[:,12:]).mean() if styled and len(b)>28 else 0.
    return dict(seed=c['seed'],v=v,spm=spm,gap=gap,std=std,slip=slide,sway=sway,err=err,ok=ok,fall=fail(q),x=q[0],style=sq,steps=len(a),bw=np.percentile(b[:,6],99),lat=np.std(b[:,1]),single=np.mean(down.sum(1)==1),elapsed=time.perf_counter()-t0)
if __name__=='__main__':
    jobs=[]
    for j in range(14):
        for k in [-1,1]:
            z=np.zeros(14);z[0]=1.5;z[j]+=k*1.6
            jobs.append((case(2180002,.405,4.),z,'match0',False))
    with ProcessPoolExecutor(9) as pool:
        a=list(pool.map(sim,jobs))
    put(O/'sensitivity.json',a)
    for i,r in enumerate(a): print(i//2,i%2,*[round(float(r[k]),4) for k in ['v','spm','gap','lat','single','err','fall','x']])
