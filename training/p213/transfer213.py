"""Live adaptive handoff from a recorded, contact-free walking prefix.
A common training-only trajectory is re-indexed by lift phase, not wall time.
"""
from init213 import *
from p20.arm.kinematic import Reach,EDGE
@lru_cache(maxsize=1)
def source13():
    with np.load(FIXED) as z:
        phases=z['phase'];off=np.flatnonzero(phases=='lift')[0]-1
        return z['ctrl'][off:],phases[off:],z['qpos'][off:]
def align13(a,arr):
    u,ph,q=arr
    # Keep current hip/ankle loading, with the independent reach increment on top.
    diff=a.d.ctrl[:12]-u[0,:12]
    a.delta=diff.copy()
    a.commands=u.copy()
    a.commands[:,:12]+=diff
    a.phases=ph.copy()
    a.lever=int(np.flatnonzero(ph=='lever')[0]);a.release=int(np.flatnonzero(ph=='release')[0])
    a.withdraw=int(np.flatnonzero(ph=='lower')[0])
    a.kin=Reach(a.m);a.qref=q;a.shift=np.zeros(7)
def adjust(a,j,target):
    # Infer hand offset from current robot pose and the fixed calibration only.
    idx=min(len(a.qref)-1,max(0,round(j)-1))
    q=a.qref[idx];d=a.d;kin=a.kin
    u=target.copy()
    gain=servo.slow(j/36)*(1.-servo.slow((j-a.withdraw-26)/38))
    if gain>0:
        scratch=kin.s;scratch.qpos[:36]=q[:36]
        mj.mj_kinematics(a.m,scratch)
        goal,R=kin.hand(scratch);heading=np.arctan2(R[2,0],R[0,0])
        sol=kin.solve(d.qpos,q[29:36],goal,heading,3)
        a.shift+=.32*(np.clip(sol-q[29:36],-.22,.22)-a.shift)
        u[22:]+=gain*a.shift
    return np.clip(u,*a.m.actuator_ctrlrange.T)
class Pilot(Sim):
    def __init__(self,c,path):
        self.c=c
        self.m,self.d,self.mon,self.feet,self.x,self.y=config(c)
        self.wrist=[self.m.body(n+'_wrist_yaw_link').id for n in ('left','right')]
        self.rows=[];self.sub=[];self.features=[];self.guard=False
        self.save('init');self.note()
        with np.load(path) as z:
            assert not z['contacts2'].any()
            pre=z['ctrl'][1:-1];labels=z['phase'][1:-1]
        for u,phase in zip(pre,labels):self.tick(u,phase)
        self.base=self.d.qpos[:7].copy()
        self.k=len(pre);align13(self,source13())
def example(job):
    i,g=job
    a=Pilot(nominal(i),old_pre(i,g))
    for k in range(1,len(a.commands)):
        a.tick(adjust(a,k,a.commands[k]),a.phases[k])
        if fall(a.d.qpos):break
    r=a.score()
    return i,g,r['door'],r['contact'],r['success'],r['fall'],round(r['peak'],2),round(r['max_angle'],3),k
if __name__=='__main__':jobs13(example,[(i,g) for i in range(2522600,2522608) for g in ['P205','P206']],'pilot')
