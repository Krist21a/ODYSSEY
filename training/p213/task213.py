from prepare213 import *
from learn213 import *
from samples212 import raw212
def adapt13(a,j,target,depth=0.):
    # Pose relative to each ankle cancels live root translation. Anchor measured once
    # at the pre-contact handoff to the frozen locomotor's simulated odometry frame.
    i=min(len(a.qref)-1,max(0,round(j)-1))
    t0=max(0.,j-1.);i=int(t0);i1=min(i+1,len(a.qref)-1)
    q=a.qref[i]+(a.qref[i1]-a.qref[i])*(t0-i);d=a.d;kin=a.kin
    u=target.copy()
    gain=servo.slow((j-a.entry+1)/15)*(1.-servo.slow((j-a.withdraw-26)/38))
    if gain>0:
        scratch=kin.s;scratch.qpos[:36]=q[:36]
        mj.mj_kinematics(a.m,scratch)
        goal,R=kin.hand(scratch);heading=np.arctan2(R[2,0],R[0,0])
        goal[0]+=depth
        current=d.qpos.copy()
        current[:3]+=(a.anchor-d.geom_xpos[a.feet].mean((0,1)))
        sol=kin.solve(current,q[29:36],goal,heading,3)
        a.shift+=.40*(np.clip(sol-q[29:36],-.22,.22)-a.shift)
        u[22:]+=gain*a.shift
    # Stabilize the committed base orientation with bilateral ankle feedback.
    a.corr=np.clip(getattr(a,'gain',.75)*2.*(d.qpos[4:6]-a.base[4:6])+.075*d.qvel[3:5],-.08,.08)
    for j0 in (0,6):
        u[j0+4]+=a.corr[1]
        u[j0+5]+=a.corr[0]
    return np.clip(u,*a.m.actuator_ctrlrange.T)
class Trial13(Sim):
    def __init__(self,c,path,gain=1.05):
        self.gain=gain
        self.c=c;self.m,self.d,self.mon,self.feet,self.x,self.y=config(c)
        self.wrist=[self.m.body(n+'_wrist_yaw_link').id for n in ('left','right')]
        self.rows=[];self.sub=[];self.features=[];self.guard=False
        self.save('init');self.note()
        with np.load(path) as z:
            assert not z['contacts2'].any()
            pre=z['ctrl'][1:];labels=z['phase'][1:]
        for u,phase in zip(pre,labels):self.tick(u,phase)
        self.base=self.d.qpos[:7].copy()
        self.k=len(pre);self.entry=int(np.sum(labels=='lift'))
        self.anchor=self.d.geom_xpos[self.feet].mean((0,1))
        align13(self,source13())
        self.delta=self.d.ctrl[:12]-source13()[0][self.entry,:12]
        self.commands[:,:12]=source13()[0][:,:12]+self.delta
        self.raw=[];self.track=[];self.i=float(self.entry)
        for j in range(self.entry+1,self.lever+1):
            self.tick(adapt13(self,j,self.commands[j]),self.phases[j])
        self.i=float(self.lever)
        self.t0=self.d.time
    def drive(self,rate,depth=0.,phase='probe'):
        self.i=min(self.i+rate,len(self.commands)-1.)
        u=adapt13(self,self.i,self.at(self.i),depth)
        d=self.d
        old=d.ctrl.copy()
        for j in range(10):
            v=d.qvel[28:35].copy();d.ctrl[:]=old+((j+1)/10)*(u-old)
            mj.mj_step(self.m,d);self.mon.step(d);self.note()
            self.raw.append(raw212(d,v))
        mj.mj_fwdPosition(self.m,d);self.save(phase)
    def retreat(self,abort=False):
        if abort:
            j=self.release+round(.5*(self.withdraw-self.release))
            orig=self.d.ctrl.copy();end=adapt13(self,j,self.at(j))
            for n in range(1,24):self.tick(orig+(end-orig)*servo.slow(n/23),'retreat')
        else:j=int(self.i)
        for i in range(j+1,len(self.commands)):
            self.tick(adapt13(self,i,self.commands[i]),self.phases[i])
def measure213(job):
    i,g,k,*p=job
    c=nominal(i)
    if k=='locked':c.update(locked=True)
    if k=='heavy':c.update(damping=2.,friction=18.)
    a=Trial13(c,pre13(i,g),*(p or [.75]))
    for j in range(150):a.drive(1. if j<16 else .14)
    raw=np.array(a.raw);est=pressure13(raw)
    pk=a.mon.peak_l;pp=a.mon.imp_l
    if k!='locked':
        while a.i+.90<a.release:a.drive(.90,(.001 if k=="normal" else .009)*servo.slow((a.i-a.lever-30)/22),'press')
    a.retreat(k=='locked')
    r=a.score()
    return i,g,k,a.gain,r['door'],r['contact'],r['success'],r['fall'],round(r['peak'],2),round(r['max_angle'],3),round(pk,2),round(pp,2),round(float(est.max()),2),np.round(label13(est),2).tolist()
if __name__=='__main__':
    jobs13(measure213,[(i,g,k) for k in ('normal','locked','heavy') for i,g in [(2522600,'P205'),(2522600,'P206'),(2522601,'P206'),(2522602,'P206'),(2522606,'P206')]],'first',2)
