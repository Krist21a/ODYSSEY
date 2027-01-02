"""Causal locomotion feedback, handed off BEFORE contact to an independent motor template.
The approach uses a fixed trained look/arm schedule, not a camera or live fixture state.
"""
from pilot212 import *
from functools import lru_cache
@lru_cache(maxsize=10)
def schedule212(src):
    with np.load(src) as z:
        return {k:z[k] for k in ('ctrl','qpos','phase','signals','new_params','weights','theta') if k in z}
def prefix203(m,d,feet,arr):
    # Adapted from locomotion203.py. Includes no door/lever reads.
    c=nominal(2521100)
    pars=arr['new_params'];theta=arr['theta'];z=arr['weights']
    g=L.advance.final().copy();g[17]+=z[0];g[16]+=z[1];g[22]+=z[2];g[15]=pars[1];g[16]=pars[2]
    ctrl=L.advance.Controller(g);L.phasecontrol(ctrl,pars)
    finish=L.Landing(theta,feet,distxy=np.array([c['dist'],c['side']]))
    st=L.view(d);stand=m.key_ctrl[m.key('stand').id]
    plan=L.Profile(c,pars,z);lat=0.
    for i in range(np.flatnonzero(arr['phase']=='lift')[0]-1):
        v,w=plan.command(d.qpos)
        u=L.policy_target(ctrl,st,stand,v,w);eta=(plan.N-i)*.02
        s=arr['signals'][i]
        u[12]+=s[3];u[14]+=s[4]
        centroid=d.geom_xpos[feet].mean(1);support=feet_down(m,d,feet).any(1)
        com=d.subtree_com[1].copy()
        lateral=np.average(centroid[:,1],weights=1.+5*support)-com[1]
        lat+=.19*(np.clip(lateral,-.09,.09)-lat)
        u[13]-=z[8]*lat*min(1.,v/.18)
        lift=s[6]
        if lift>0:
            ready=np.array([z[10],-.212,-.06,z[11],.19,-.16,.17])
            u[22:29]+=lift*(ready-u[22:29]);u[15]+=.074*lift;u[18]-=.114*lift
        yield np.clip(finish.finish(d,u,eta,support,com,pars),*m.actuator_ctrlrange.T)
class Session212(Sim):
    def __init__(self,c,src=FIXED,driver=prefix203):
        self.c=c;self.src=src
        arr=schedule212(str(src))
        self.commands=arr['ctrl'];self.phases=arr['phase']
        self.lever=int(np.flatnonzero(self.phases=='lever')[0])
        self.release=int(np.flatnonzero(self.phases=='release')[0])
        self.withdraw=int(np.flatnonzero(self.phases=='lower')[0])
        self.m,self.d,self.mon,self.feet,self.x,self.y=config(c)
        self.wrist=[self.m.body(n+'_wrist_yaw_link').id for n in ('left','right')]
        self.rows=[];self.sub=[];self.features=[];self.maxt=0.
        self.save('init');self.note()
        for k,u in enumerate(driver(self.m,self.d,self.feet,arr),1):
            self.tick(u,self.phases[k])
        self.endprefix=k;self.approach_error=self.d.qpos[:3]-arr['qpos'][k,:3]
        for j in range(k+1,self.lever+1):self.tick(self.commands[j],self.phases[j])
        self.i=float(self.lever);self.start=self.d.time;self.guard=False
def assess(j):
    c=nominal(j)
    t=time.perf_counter();a=Session212(c)
    err=a.d.qpos[:3]-schedule212(str(FIXED))['qpos'][a.lever,:3]
    for i in range(a.lever+1,len(a.commands)):a.tick(a.commands[i],a.phases[i])
    r=a.score()
    return j,np.round(a.approach_error,4).tolist(),np.round(err,4).tolist(),r['door'],r['success'],r['fall'],round(r['peak'],1),round(a.mon.peak_d,1),round(time.perf_counter()-t,2)
def jobs212(fn,items,n,log):
    with ProcessPoolExecutor(n) as ex,(D12/(log+'.log')).open('a',encoding='utf-8') as f:
        for i,r in enumerate(ex.map(fn,items)):
            print(i+1,r,file=f,flush=True)
            if i<3 or i%7==6:print(i+1,r,flush=True)
if __name__=='__main__':jobs212(assess,list(range(2532000,2532008)),5,'feedback')
