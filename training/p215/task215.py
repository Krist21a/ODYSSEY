"""Parameterized, force-instrumented servo, initialized from a previous real trajectory."""
from hand215 import *
import os
NEW=os.environ.get('DFQ_STAGE','clean')=='clean'
RUN=HERE/('clean' if NEW else 'run')
Z=dict(np.load(BASE/'take.npz'))
PROFILE=dict(np.load((RUN if NEW else HERE)/'prefix.npz'))
H=804;END=len(Z['ctrl'])-1
stamps=(np.arange(END+1)-94)*.5
def ease(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)
def path(hold):
    t,v=zip(*hold);j=np.clip(np.searchsorted(t,stamps)-1,0,len(t)-2)
    t=np.asarray(t);v=np.asarray(v)
    a=ease((stamps-t[j])/(t[j+1]-t[j]))
    return v[j]+(v[j+1]-v[j])*a.reshape((len(a),)+(1,)*(v.ndim-1))
@lru_cache(None)
def kin():
    m,d,*_=world();w=m.body('right_wrist_yaw_link').id
    jac=np.zeros((3,m.nv));jr=np.zeros_like(jac);sol=np.zeros((END+1,7,6))
    for j in range(H,END+1):
        d.qpos[:36]=Z['qpos'][j,:36];mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
        mj.mj_jac(m,d,jac,jr,d.xpos[w],w)
        J=np.vstack([jac[:,28:35],jr[:,28:35]*.115])
        sol[j]=J.T@np.linalg.inv(J@J.T+np.eye(6)*.00082)
    return sol
VMAX=.02*np.array([.47,.19,.47,.47,.47,.47])
class Trial:
    def __init__(self,case=SCENE,export=False):
        self.case=case
        self.m,self.d,self.a,self.feet,self.x,self.y=world(case=case)
        m=self.m;d=self.d
        self.ids=[m.geom('dex_'+n+('_3' if n=='thumb' else '_1')).id for n in DIGITS]
        self.names=[m.geom(i).name for i in range(m.ngeom)]
        self.kinds={i:j for j,n in enumerate(DIGITS) for i,s in enumerate(self.names) if s.startswith('dex_'+n+'_')}
        self.other=set(i for i,s in enumerate(self.names) if s.startswith('cab_'))-self.a.doors-self.a.levers
        self.lever=m.geom('cab_lever_pad').id
        self.arm=set(self.kinds)|{m.geom('right_palm').id}
        self.log=export;self.origin=np.array([self.x,self.y,0.])
        self.force=np.zeros(6);self.longest=0;self.run=0;self.hold=0;self.arc=0.;self.peak=0.;self.hit='';self.detail=[]
        self.prev=0.;self.worst=0.;self.dpeak=0.;self.offpeak=0.;self.states=[];self.samples=[]
        if export:self.sample(np.zeros(5));self.state()
    def sample(self,fn):
        a=self.a;self.samples.append((self.d.ctrl.copy(),[a.fd,a.fl],[a.door,a.lever],[a.opened,a.power],fn.copy()))
    def state(self):
        self.states.append((self.d.qpos.copy(),self.d.qvel.copy(),self.d.ctrl.copy()))
    def clone(self):
        b=copy.copy(self);b.d=copy.copy(self.d);b.a=copy.copy(self.a);b.a.wrench=self.a.wrench.copy();b.a.events=self.a.events.copy();b.detail=[];return b
    def measure(self):
        d=self.d;m=self.m;a=self.a
        grip=np.zeros(5);top=bottom=0.
        for j,ct in enumerate(d.contact):
            g,b=ct.geom
            if b in self.arm:g,b=b,g
            if g not in self.arm:continue
            if b in self.other:
                mj.mj_contactForce(m,d,j,self.force)
                if self.force[0]>self.peak:self.peak=self.force[0];self.hit=self.names[g]+'_'+self.names[b]+'_'+str(round(d.time,3))
            if b==self.lever and g in self.kinds:
                mj.mj_contactForce(m,d,j,self.force);v=self.force[0];k=self.kinds[g];grip[k]+=v
                local=d.geom_xmat[b].reshape(3,3).T@(ct.pos-d.geom_xpos[b])
                if abs(local[2])>.037 and abs(np.dot(ct.frame[:3],d.geom_xmat[b].reshape(3,3)[:,2]))>.80:
                    if local[2]>0 and k:top+=v
                    if local[2]<0 and not k:bottom+=v
        if min(top,bottom)>.065:
            self.run+=1;self.hold+=1;self.arc+=max(0.,a.lever-self.prev);self.longest=max(self.longest,self.run)
        else:self.run=0
        self.prev=a.lever
        return grip
    def walk(self):
        for c in PROFILE['ctrl'][1:]:
            self.d.ctrl[:]=c
            for _ in range(10):
                mj.mj_step(self.m,self.d);self.a.step(self.d)
                if self.log:self.sample(self.measure())
            mj.mj_fwdPosition(self.m,self.d)
            if self.log:self.state()
        return self
    def play(self,u,first=805,last=END,verbose=False,law=None):
        d=self.d;m=self.m;a=self.a
        for i in range(first,last+1):
            cmd=np.clip(u[i],*m.actuator_ctrlrange.T)
            if law is not None:cmd=law.adjust(i,cmd,u)
            old=d.ctrl.copy()
            cmd[29:]=np.clip(cmd[29:],old[29:]-VMAX,old[29:]+VMAX)
            if law is not None:law.begin()
            for k in range(1,11):
                d.ctrl[:]=old+(.1*k)*(cmd-old)
                mj.mj_step(m,d);a.step(d);fn=self.measure()
                if law is not None:law.touch(fn)
                if self.log:self.sample(fn)
            mj.mj_fwdPosition(m,d)
            if self.log:self.state()
            if verbose and i%8==0 and 990<i<=1140:
                tip=(d.geom_xpos[self.ids]-self.origin).ravel()
                pairs=[self.names[g]+' '+self.names[b] for g,b in d.contact.geom if b==self.lever or g==self.lever]
                print((i-94)*.5,round(a.door,2),round(a.lever,2),np.round(tip[[0,1,2,9,10,11]],3),np.round(fn,2),round(self.peak,1),round(a.peak,2),self.hold,pairs[:2])
            if d.qpos[2]<.58:break
        return self
    def report(self):
        a=self.a
        return dict(pwr=a.power,t=a.t_on,door=a.door,angle=a.lever,hand=a.peak_d,f=a.peak_l,imp=a.imp_l,side=self.peak,geom=self.hit,hold=self.hold*2,pair=self.longest*2,arc=self.arc,z=self.d.qpos[2],events=a.events)
    def store(self,path):
        q,v,c=map(np.array,zip(*self.states));u,ct,dev,on,grip=map(np.array,zip(*self.samples))
        np.savez_compressed(path,qpos=q,qvel=v,ctrl=c,ctrl2=u,contacts2=ct,device2=dev,power2=on,grip2=grip,scenario=json.dumps(self.case),time=.02*np.arange(len(q)),time2=.002*np.arange(len(u)),result=json.dumps(self.report()))
@lru_cache(None)
def seed():return Trial().walk()
