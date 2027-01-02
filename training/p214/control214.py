"""Parameterized, force-instrumented servo, initialized from a previous real trajectory."""
from hand214 import *
import digits
W=digits.load('best')['p']
Z=dict(np.load(BASE/'take.npz'))
PROFILE=dict(np.load(HERE/'match.npz'))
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
def ctrl(p):
    # X/Z offsets in m, time given as real 25 Hz film coordinates, no state writes.
    dx,dz,thumb,flex,down,turn,pull,shut,rel,load,probe,rate,arch=p
    shift=PROFILE['ctrl'][-1,:29]-Z['ctrl'][H]
    active=path([(355.,0.),(365.,1.),(534.,1.),(564.,0.)])
    off=path([(355.,0.),(367.,1.),(377.,1.),(394.,0.)])
    lever=path([(434.,0.),(459.,1.),(517.,1.),(540.,0.)])
    pinch=path([(476.,0.),(shut,1.),(rel,1.),(rel+10,0.)])
    press=path([(485.,0.),(508.,1.),(516.,1.),(535.,0.)])
    dp=np.zeros((len(stamps),6))
    dp[:,0]=pull*off+dx*path([(443.,0.),(476.,1.),(516.,1.),(536.,0.)])+load*press+path([(374,0),(387,-.012),(404,0),(430,.0)])
    dp[:,1]=-.064*lever
    dp[:,2]=.011*off+dz*lever+down*press
    dp[:,4]=.115*turn*lever
    u=np.zeros((END+1,39))
    u[:,:29]=Z['ctrl']+shift
    u[:,22:29]+=np.einsum('ijk,ik->ij',kin(),dp)
    curl=PROFILE['ctrl'][-1,29:].tolist()
    fist=[.58,.83,.79,1.07,.82,1.09,.77,1.07,.82,1.16]
    door=[.60,.50,.005,.17,.035,.19,.15,.3,.4,.66]
    clear=[.48,.75,.13,.32,.18,.4,.24,.46,.46,.74]
    spread=[-.618,-.085,-.115,.04,-.116,.045,-.112,.05,-.125,.055]
    grasp=[thumb,-.025,flex,.035,flex+.012,.026,flex+.019,.028,probe,.20]
    op=[-.584,-.058,-.27,.01,-.24,.04,-.245,.07,-.18,.13]
    u[:,29:]=path([(355.,curl),(368.,fist),(387.,door),(419.,door),(435.,clear),(456.,spread),(469.,spread),(shut,grasp),(rel,grasp),(rel+9.,op),(533.,op),(552.,clear),(590.,curl)])
    u[:,29]+=rate*press+path([(435.,0.),(457.,arch),(469.,arch),(shut,0.)])
    return u
INIT=np.array([.030,-.005,-.49,.035,-.010,.14,-.074,478.,500.,.006,.20,.04,.018])
class Trial:
    def __init__(self,case=SCENE,export=False):
        self.case=case
        self.m,self.d,self.a,self.feet,self.x,self.y=world(case=case)
        m=self.m;d=self.d
        self.ids=[m.geom('dex_'+n+'_tip').id for n in DIGITS]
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
                if self.force[0]>self.peak:self.peak=self.force[0];self.hit=self.names[g]+'_'+self.names[b]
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
            if i>=810:
                ax,bx,cx=u[i,29:],u[i-1,29:],u[i-2,29:]
                xx=np.stack([ax,(ax-bx)/.025,(bx-cx)/.025,(bx-d.qpos[36:46])/.055,d.qvel[35:45]/2.,(d.ctrl[29:]-bx)/.2],axis=1).clip(-3,3)
                pred=digits.forward(W,xx[None])[0][0]*digits.CAP
                cmd[29:]+=np.clip(pred,-.028,.028)*(.24 if 954<=i<=1148 else .5)
                np.clip(cmd,*m.actuator_ctrlrange.T,out=cmd)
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
if __name__=='__main__':
    r=seed().clone().play(ctrl(INIT),verbose=True)
    print(r.report())
