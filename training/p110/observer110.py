"""One-tick centroidal innovation from a separate, fixed-friction nominal G1.
No access to simulator data apart from current qpos/qvel and our own last target.
"""
from common110 import DT, np,mj,lru_cache
from g1_env import _template
from types import SimpleNamespace

@lru_cache(maxsize=1)
def nominal():
    # Reuse only the immutable XML template. The randomized experiment uses
    # a different model object and a separate data arena.
    m=_template()
    return SimpleNamespace(model=m,data=mj.MjData(m),stand=m.key_ctrl[m.key('stand').id].copy(),
                           _lo=m.actuator_ctrlrange[:,0],_hi=m.actuator_ctrlrange[:,1])

def momentum(m,d):
    mj.mj_kinematics(m,d)
    mj.mj_comPos(m,d)
    mj.mj_comVel(m,d)
    mj.mj_subtreeVel(m,d)
    vx,vy,_=d.subtree_linvel[1]
    ax,ay,_=d.subtree_angmom[1]
    scale=1./(m.body_subtreemass[1]*max(.45,d.subtree_com[1,2]))
    return vx+ay*scale,vy-ax*scale

class Observer:
    def __init__(self):
        self.previous=None
        self.jx=self.jy=0.
        self.dx=self.dy=self.strength=0.
        self.age=-1
    def measure(self,e):
        body=nominal();m=body.model;d=body.data
        if self.previous is not None:
            d.qpos[:],d.qvel[:],d.ctrl[:]=self.previous
            d.qacc_warmstart.fill(0.)
            mj.mj_step(m,d,nstep=10)
            vx,vy=momentum(m,d)
            d.qpos[:]=e.data.qpos;d.qvel[:]=e.data.qvel
            x,y=momentum(m,d)
            self.dx=x-vx;self.dy=y-vy
            size=(self.dx**2+self.dy**2)**.5
            if size>.014:
                if self.age<0 or self.age>12:
                    self.age=0
                    self.jx=self.jy=0.
                self.jx+=self.dx;self.jy+=self.dy
            if self.age>=0:self.age+=1
            self.strength=size
        return self.age
    def record(self,e,out):
        body=nominal()
        val=np.clip(body.stand+np.clip(out,-1.5,1.5),body._lo,body._hi)
        self.previous=e.data.qpos.copy(),e.data.qvel.copy(),val
if __name__=='__main__':
    from common110 import *
    from types import SimpleNamespace
    for seed in (2884501,4776103,4776113,4776134,4776117):
        s=old(seed);t=s['pulses'][0][0];arr=[]
        r=run('p19',s)
        b=Observer()
        for i in range(r.n+1):
            e=SimpleNamespace(data=SimpleNamespace(qpos=r.q[i],qvel=r.u[i]))
            b.measure(e)
            if i<r.n:b.record(e,r.ctrl[i+1]-STAND)
            arr.append([b.dx,b.dy,b.strength])
        a=np.array(arr)
        print(s['pulses'],s['mu'],r.fall,'noise',a[:t+1,2].max(),a[t+6:,2].max(),a[t+1:t+6].round(4))
