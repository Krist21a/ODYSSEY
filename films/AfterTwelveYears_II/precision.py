"""Contact-conditioned servo revision. Original commands are references, never poses."""
from layout import *
import mujoco as mj,copy
sys.path.insert(0,str(T/'p213'))
from run213 import Sim,config,tilt
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
z=dict(np.load(F/'reference213.npz'))
scenario=json.loads(str(z['scenario']))
H=804
def jerkmetric(q,v,u,w):
    a=v[H:,28:35]
    speed=np.linalg.norm(a,axis=1)
    e=np.linalg.norm(np.diff(a,axis=0),axis=1)/.02
    palm=np.linalg.norm(np.diff(w[H:,1],axis=0),axis=1)/.02
    return dict(arm_rad_s=speed.max(),command_jump_rad=abs(np.diff(u[H:],axis=0)).max(),acc_rms=np.mean(e**2)**.5,wrist_m_s=palm.max(),return_m_s=palm[-160:].max(),tilt=max(map(tilt,q[H:])))
@lru_cache(None)
def origin():
    a=Sim.__new__(Sim);a.c=scenario
    a.m,a.d,a.mon,a.feet,a.x,a.y=config(scenario)
    a.wrist=[a.m.body(k+'_wrist_yaw_link').id for k in ['left','right']]
    a.rows=[];a.sub=[];a.features=[];a.guard=False;a.save('init');a.note()
    for j in range(1,H+1):a.tick(z['ctrl'][j],z['phase'][j])
    assert np.array_equal(a.d.qpos,z['qpos'][H])
    return a
def smooth(x):
    x=np.clip(x,0,1);return x**3*(10+x*(-15+6*x))
def schedule(rise,fil):
    c=z['ctrl'].copy()
    # Ease shoulder and elbow out of the previous rest posture, then merge into reaching.
    for j in range(1,rise+1):
        v=smooth(j/rise)
        c[H+j,12:]=(1-v)*c[H,12:]+v*c[H+j,12:]
    idx=np.arange(-24,25);K=np.exp(-.5*(idx/fil)**2);K/=K.sum()
    buf=c.copy()
    for k in range(29):
        b=np.pad(c[H:,k],24,mode='edge')
        buf[H:,k]=np.convolve(b,K,'valid')
    buf[H:H+8]=c[H]+smooth(np.arange(8)[:,None]/7)*(buf[H:H+8]-c[H])
    return buf
def run(job,savefile=False):
    rise,fil,gain,depth,probe,hold=job
    a=origin().fork();d=a.d;m=a.m
    path=schedule(rise,fil)
    ix=float(H);fo=[];wait=None;detent=None;ctrl2=[];touch=None;reaction=None;h=[];delayed=None;corr=np.zeros(2)
    J=np.zeros((3,m.nv));palm=m.geom('right_palm').id
    for step in range(728):
        vel=1.
        if 867<=ix<=881:vel=.86
        elif 938<=ix<975:vel=.91
        elif 993<=ix<1078:vel=1.42
        elif 1078<=ix<1095:vel=.84
        elif 1125<=ix<1168:vel=.95
        elif 1168<=ix<1255:vel=.93
        if touch is not None and step-touch<probe:vel=.14
        if touch is not None and step-touch==probe:reaction=d.time
        if detent is not None and step-detent<hold and ix<1126:vel=.07
        ix=min(ix+vel,len(path)-1.)
        j=int(ix);alpha=ix-j
        u=path[j]+alpha*(path[min(len(path)-1,j+1)]-path[j])
        diff=2*(d.qpos[4:6]-z['qpos'][j-1,4:6])+.075*(d.qvel[3:5]-z['qvel'][j-1,3:5])
        corr+=.46*(np.clip(diff*gain,-.048,.048)-corr)
        u[[4,10]]+=corr[1];u[[5,11]]+=corr[0]
        if 1000<ix<1170:
            mj.mj_jac(m,d,J,None,d.geom_xpos[palm],a.wrist[1]);A=J[:,28:35]
            target=depth*smooth((ix-1000)/70)*smooth((1170-ix)/42)
            delta=A.T@np.linalg.solve(A@A.T+.003*np.eye(3),np.array([target,0.,0.]))
            u[22:]+=np.clip(delta,-.10,.10)
        u=np.clip(u,*m.actuator_ctrlrange.T)
        old=d.ctrl.copy();fd=fl=0.
        for k in range(10):
            d.ctrl[:]=old+((k+1)*.1)*(u-old)
            if savefile:ctrl2.append(d.ctrl.copy())
            mj.mj_step(m,d);a.mon.step(d);a.note()
            fd=max(fd,a.mon.fd);fl=max(fl,a.mon.fl)
        mj.mj_fwdPosition(m,d);a.save(z['phase'][j])
        if fl>.45 and touch is None:touch=step
        if touch is not None and a.mon.lever>.27 and detent is None:detent=step
        h.append([d.time,ix,fd,fl,a.mon.lever])
        if ix>=len(path)-1 or d.qpos[2]<.6:break
    r=a.score();q,v,u,phase,down,wrist,com,motor=map(np.asarray,zip(*a.rows));s=np.array(a.sub)
    r.update(jobs=job,method='P208 Balance / P213 servo reference + contact governor',handoff=H*.02,events=a.mon.events,doorpeak=s[:,0].max(),guard_t=reaction,**jerkmetric(q,v,u,wrist))
    r['safe_success']=bool(r['success'] and r['peak']<=20 and r['impulse']<=2.5 and r['doorpeak']<20 and reaction is not None)
    if savefile:
        assert r['safe_success']
        np.savez_compressed(F/'take.npz',qpos=q,qvel=v,ctrl=u,ctrl2=np.concatenate([z['ctrl2'][:H*10+1],ctrl2]),phase=phase,time=.02*np.arange(len(q)),contact=down,wrists=wrist,com=com,actuator_force=motor,contacts2=s[:,:2],device2=s[:,2:4],power2=s[:,4:].astype(bool),time2=.002*np.arange(len(s)),scenario=z['scenario'],result=json.dumps(r),governor=h)
        save(F/'selected.json',dict(result=r,old=jerkmetric(z['qpos'],z['qvel'],z['ctrl'],z['wrists']),source=sha(F/'reference213.npz'),take=sha(F/'take.npz')))
    return r
if __name__=='__main__':
    if len(sys.argv)>1:
        cfg=read(F/'profile.json');print(run(cfg,True))
    else:
        jobs=[(r,f,g,dp,7,8) for r,f in [(36,4),(45,5),(48,6),(53,7)] for g in (.42,.85) for dp in (0.,.0025)]
        with ProcessPoolExecutor(4) as pool:
            rows=[]
            for r in pool.map(run,jobs):
                rows.append(r);print(r['jobs'],r['safe_success'],*[round(r[k] or 0,3) for k in ['arm_rad_s','wrist_m_s','acc_rms','doorpeak','peak','max_angle','power_t','tilt']],flush=True)
        save(F/'sweep.json',rows)
