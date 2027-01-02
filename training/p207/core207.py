"""Independent actor and MuJoCo plant. No import or callback to any gait policy."""
from pathlib import Path
import math,sys,json,time,hashlib,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
D=Path(__file__).resolve().parent;T=D.parent;R=D/'run';sys.path.insert(0,str(T))
from p116.cabinet import build
def put(p,x):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=1,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item(),allow_nan=False),encoding='utf-8')
def read(p):return Path(p).read_text(encoding='utf8')
def data(p):return json.loads(read(p))
def world():
    m=build(x=500.285,y=-.12)
    for i in range(m.ngeom):
        if m.geom(i).name.startswith('cab_'):
            m.geom_contype[i]=m.geom_conaffinity[i]=0;m.geom_rgba[i,3]=0
    feet=np.array([np.flatnonzero((m.geom_bodyid==m.body(n+'_ankle_roll_link').id)&(m.geom_type==mj.mjtGeom.mjGEOM_SPHERE)) for n in ['left','right']])
    assert m.opt.timestep==.002 and m.nu==29 and m.jnt_type[0]==0 and m.opt.gravity[2]==-9.81
    return m,feet
def reset(m,feet,c):
    d=mj.MjData(m);m.geom_friction[feet,0]=c['mu']
    mj.mj_resetDataKeyframe(m,d,m.key('stand').id)
    g=np.random.default_rng(c['seed'])
    mj.mju_quatIntegrate(d.qpos[3:7],g.uniform(-.008,.008,3),1.)
    d.qpos[7:36]+=g.uniform(-.004,.004,29);d.qvel[3:6]=g.uniform(-.018,.018,3)
    mj.mj_fwdPosition(m,d)
    d.qpos[2]+=.00004-np.min(d.geom_xpos[feet,2]-m.geom_size[feet,0]);mj.mj_forward(m,d)
    return d
def case(i,v=.405,dist=4.):
    rng=np.random.default_rng(i)
    return dict(seed=int(i),request=v,dist=dist,side=float(rng.uniform(-.038,.038)),mu=float(rng.uniform(.46,.78)),right=bool(i%2),flat=True,mode='idle',resistance=1.,locked=False,g=9.81,group='independent')
P=np.array([6,7,8,9,10,11,0,1,2,3,4,5,12,13,14,22,23,24,25,26,27,28,15,16,17,18,19,20,21])
Sign=np.array([1,-1,-1,1,1,-1]*2+[-1,-1,1]+[1,-1,-1,1,-1,1,-1]*2)
def mirror(x):return x[...,P]*Sign
ST=np.array([0.]*15+[.2,.2,0,1.28,0,0,0,.2,-.2,0,1.28,0,0,0])
SC=np.array([.32,.14,.08,.45,.27,.15]*2+[.10,.065,.07]+[.3,.065,.08,.14,.07,.06,.06]*2)
def heading(q):return math.atan2(2*(q[3]*q[6]+q[4]*q[5]),1.-2*(q[5]**2+q[6]**2))
def tilt(q):return 2*math.asin(min(1.,math.hypot(q[4],q[5])))
def fail(q):return q[2]<.58 or tilt(q)>.78
def clip(a):return min(1.,max(0.,a))
def smooth(a):
    a=clip(a);return a*a*(3-2*a)
class State:
    def __init__(self,c):
        self.c=c;self.p=-.379*math.pi;self.last=None;self.lp=np.zeros(5);self.stop=-1;self.r=c['right']
    def sense(self,q,u,prev,i,phase=None):
        c=self.c;sg=-1 if self.r else 1
        x=q[0];left=c['dist']-x;v=c['request']
        if left<.034 and self.stop<0 and i>60:self.stop=i
        t=i*.02;walk=smooth((t-.48)/.24);ret=(i-self.stop)*.02 if self.stop>=0 else -1.
        active=walk*(1.-smooth(ret/.22))
        if phase is not None:self.p=phase
        if self.last is None:self.last=q[:3].copy()
        vel=(q[:3]-self.last)*50;self.last=q[:3].copy()
        a,b,e,f=q[3:7];roll=sg*2*(a*b+e*f);pitch=2*(a*e-b*f)
        gyro=u[3:6]*[sg,1,sg]
        self.lp+=.23*(np.array([vel[0],sg*vel[1],*gyro])-self.lp)
        j=q[7:36];ju=u[6:35]
        if self.r:j=mirror(j);ju=mirror(ju);prev=mirror(prev)
        p=self.p;si,co=math.sin(p),math.cos(p)
        brake=smooth((.47-left)/.44);speed=v*walk*(1.-.65*brake)*float(self.stop<0)
        rate=(v-.4)/.05
        nav=sg*(c['side']*min(1.,x/c['dist'])-q[1])
        core=np.array([roll*20,pitch*20,*gyro,self.lp[0]*3,self.lp[1]*6,*self.lp[2:],sg*heading(q)*7,nav*7,vel[0]*2,vel[1]*sg*5,vel[2]*5])
        driver=np.array([1.,smooth(t/.45),walk,active,speed*2.5,rate,brake,smooth(ret/.5),smooth(ret/1.55),clip(left/.7),min(1.,t/1.4),si*active,co*active])
        h=np.arange(1,7)*p
        phasevec=np.concatenate([np.sin(h),np.cos(h)])*active
        # Smooth launch basis only; no periodic timing is prescribed after launch.
        start=np.exp(-((t-np.arange(0,1.85,.065))/.069)**2)
        base=np.concatenate((core,driver,phasevec,phasevec[:3]*rate,phasevec[6:9]*rate,phasevec*brake,start,
              (j-ST)/SC*.28,ju*.10,(prev-ST)/SC*.20))
        return np.clip(base,-3.,3.)
    def tick(self,i,rate):
        if i>=25:self.p+=min(.23,max(.085,float(rate)))
class Brain:
    def __init__(self,weights):
        self.w=weights;self.fb=weights['B'];self.k=weights['rate'];self.W=weights['W'];self.bias=weights['bias']
    def features(self,x):
        return np.concatenate((x,np.tanh(x@self.W+self.bias)),axis=-1)
    def predict(self,f):
        return f@self.fb,float(f@self.k)
def load(n='bc'):return dict(np.load(R/(n+'.npz')))
def tick(m,d,action,right):
    cmd=ST+action*SC
    if right:cmd=mirror(cmd)
    d.ctrl[:]=np.clip(cmd,*m.actuator_ctrlrange.T)
    mj.mj_step(m,d,nstep=10)
def basic(br,m,feet,c,N=1100):
    d=reset(m,feet,c);st=State(c);t=time.perf_counter();mx=0.
    for i in range(N):
        x=st.sense(d.qpos,d.qvel,d.ctrl,i);f=br.features(x)
        a,rate=br.predict(f);st.tick(i,rate);tick(m,d,a,st.r)
        mx=max(mx,d.qpos[0])
        if fail(d.qpos) or (st.stop>=0 and i-st.stop>=104):break
    return dict(seed=c['seed'],steps=i+1,x=d.qpos[0],y=d.qpos[1],max_x=mx,stop=st.stop,fall=fail(d.qpos),tilt=tilt(d.qpos),secs=time.perf_counter()-t)
if __name__=='__main__':
    m,feet=world();c=case(2171000);d=reset(m,feet,c);t=time.perf_counter()
    for i in range(300):tick(m,d,np.zeros(29),False)
    r=dict(seed=c['seed'],ticks=300,elapsed=time.perf_counter()-t,z=d.qpos[2],fall=fail(d.qpos),ctrl=m.nu,dt=m.opt.timestep)
    print(r);put(R/'plant.json',r)
