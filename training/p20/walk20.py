"""G1 controller interface shared by the First Light trials. SI units. No hardware."""
from pathlib import Path
from types import SimpleNamespace
import time, os, sys, math, hashlib, json, copy
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
import numpy as np
import mujoco as mj
HERE=Path(__file__).resolve().parent
T=HERE.parent
ROOT=T.parent
RUN=HERE/'run'
sys.path[:0]=[str(T),str(T/'p113'),str(HERE)]
from g1_env import G1Env
import freeze113 as base
from weight13.transfer import Controller as Transfer
DT=.020
def serial(v):
    if isinstance(v,(np.integer,np.bool_)):return v.item()
    if isinstance(v,(np.ndarray,np.floating)):return v.tolist()
    raise TypeError(v)
def put(p,o):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.part')
    tmp.write_text(json.dumps(o,default=serial,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    os.replace(tmp,p)
def read(p):return json.loads(Path(p).read_text('utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def yaw(q):
    a,b,c,d=q[3:7];return math.atan2(2*(a*d+b*c),1.-2.*(c*c+d*d))
def tilt(q):return 2*math.asin(min(1.,math.hypot(q[4],q[5])))
def control(tag,m,d):
    if tag=='transfer':return Transfer()
    if tag=='p115':
        from p115.walk import Controller
        return Controller()
    return base.policy(tag,m,d)
def view(d):
    q=d.qpos[:36].view();v=d.qvel[:35].view()
    q.flags.writeable=False;v.flags.writeable=False
    return SimpleNamespace(data=SimpleNamespace(qpos=q,qvel=v),dt=DT)
def policy_target(c,state,stand,v=0.,w=0.):
    off=c.act(state,float(v),float(w),0)
    return stand+np.clip(off,-1.5,1.5)
def fall(q):return q[2]<.58 or tilt(q)>.78
class Approach:
    """Path planner in the fixture frame. Calibrated speed ramp and final centering."""
    def __init__(self,target,speed=.245,brake=.29,lead=0.,side=0.,kp=.0):
        self.x,self.y=target
        self.lead=lead;self.speed=speed;self.brake=brake;self.side=side;self.kp=kp
        self.stop=-1;self.clock=0;self.distance=0.;self.angle=0.
        self.v=0.;self.w=0.
    def command(self,q):
        i=self.clock;self.clock+=1
        if i<25 or self.stop>=0:return 0.,0.
        remain=self.x-self.distance-self.lead
        v=min(self.speed,.139+(self.speed-.139)*min(1.,max(0.,remain/self.brake)))
        if remain<=.001:
            self.stop=i;self.v=0.;self.w=0.
            return 0.,0.
        v=min(v,remain/DT)
        # Smooth S-curve in heading makes the final alignment tangent to the cabinet.
        a=self.distance/self.x
        path=6.*(self.y+self.side)*a*(1.-a)/self.x
        w=np.clip((path-self.angle)*4.-self.kp*(yaw(q)-self.angle),-.15,.15)
        self.distance+=DT*v*math.cos(self.angle+.5*DT*w)
        self.angle+=w*DT
        self.v=v;self.w=w
        return v,w
def trial(job):
    seed,version,dist,v,mu=job
    e=G1Env();m=e.model;d=e.data
    m.geom_friction[e._feet,0]=mu
    e.reset(seed,False);q=d.qpos;state=view(d);ctrl=control(version,m,d);plan=Approach((dist,0.),v)
    history=[];start=time.perf_counter()
    for i in range(1300):
        v,w=plan.command(q)
        d.ctrl[:]=np.clip(policy_target(ctrl,state,e.stand,v,w),e._lo,e._hi)
        mj.mj_step(m,d,nstep=10);mj.mj_fwdPosition(m,d)
        history.append([q[0],q[1],yaw(q),tilt(q),np.linalg.norm(d.qvel[:2])])
        if fall(q) or (plan.stop>=0 and i>=plan.stop+310):break
    a=np.array(history)
    out=dict(seed=seed,version=version,speed=job[3],distance=dist,mu=mu,stop=plan.stop,steps=i+1,fall=fall(q),
        last=a[-1],peak=a[:,3].max(),wall=time.perf_counter()-start,
        dock=a[plan.stop+75] if i>plan.stop+75 and plan.stop>=0 else None)
    return out
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    base.verify()
    jobs=[(seed,tag,2.16,v,mu) for seed,mu in [(241501,.61),(241502,.47),(241503,.73)] for tag in ('p113','transfer') for v in [.235,.27,.32]]
    out=[]
    with ProcessPoolExecutor(3) as ex:
        for row in ex.map(trial,jobs):
            out.append(row);print(row['version'],row['seed'],row['speed'],row['stop'],row['fall'],np.round(row['last'],3),np.round(row['dock'],3) if row['dock'] is not None else '-',round(row['wall'],2),flush=True)
            put(RUN/'baseline.json',out)
