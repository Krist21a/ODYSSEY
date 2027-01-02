"""Event-driven short-horizon rollouts of whole-body recovery skills.
Only current commands, measured qpos/qvel and the controller's history enter.
Each preview runs in its own model arena, never on the controlled robot.
"""
from common110 import *
from observer110 import nominal
from landing110 import Controller as Reactive, INIT, LO, HI, bound,sat
from types import SimpleNamespace
from copy import deepcopy

@lru_cache(maxsize=1)
def predictor():
    g=nominal()
    return mj.MjData(g.model),g.model.body('torso_link').id

def library(weights):
    # One entry is untouched P1.9. Remaining entries interpolate trained
    # redirects with fast or delayed touchdown, loading and step-out options.
    z=np.clip(weights,LO,HI)
    def option(name,mods,knee=0.,hip=0.,brake=0.,cross=0.):
        p=z.copy()
        for i,q in mods.items():p[i]=q
        return (name,p,knee,hip,brake,cross)
    return [option('transfer',{}),option('hold',{}),
            option('roll',{0:.23,1:.83,2:.62,5:.08,7:.27,13:.08,15:0.},2.35,1.95),
            option('out',{0:.265,2:.90,5:.43,7:.25,9:.035,12:.05,13:.1,14:.13},1.2,.59),
            option('plant',{0:.20,1:.95,2:.72,5:.16,7:.39,13:.31,15:-.022,16:.75},1.88,1.35,.12,.22),
            option('damp',{0:.30,1:.41,2:.62,4:.08,5:.0,6:.28,7:.50,8:.19,9:.05,13:.1,15:.0,20:.76},.84,.53),
            option('reach',{0:.275,2:.61,3:.98,4:.36,5:.20,6:.13,7:.17,13:.18,15:.0,20:.72},1.47,1.23),
            option('support',{0:.315,1:.77,2:.52,3:.94,4:.02,5:.03,6:.23,7:.15,9:.045,13:.13,14:.0,15:-.012},2.6,2.24,.065),
            option('clock',{0:.205,1:.76,2:.58,4:.0,5:.05,6:.08,7:.08,8:.0,9:.0,13:.0,14:0.,15:.0,20:.65}),
            option('cross',{0:.225,1:.90,2:.91,5:.31,7:.40,9:.058,12:.87,13:.60,15:.03},2.,.75,.13,.31)]
class Controller(Reactive):
    def __init__(self,p=None):
        z,style=p
        super().__init__(z)
        self.menu=library(z)
        self.style=style
        self.selected=1
        self.decisions=[]
        self.phase0=self.phase
        self.clock=0
        self.audit=0
    def step(self,e,v,w,cue,age):
        if self.selected==1 or not 0<age<=106:
            if self.H:
                self.H=0.;self.z[:]=self.z0;self.nominal[:]=self.gains
                self.reaction[:]=self.anchor;self.adjust.fill(0.);self.offset.fill(0.)
            return protect19.Controller.act(self,e,v,w,cue)
        name,self.par,knee,hip,brake,cross=self.menu[self.selected]
        out=self.redirect(e,v,w,cue,age)
        if not knee and not brake:return out
        a,b,c,d=e.data.qpos[3:7];u=e.data.qvel
        lateral=-2.*(a*b+c*d)-.044*u[3]
        h=max(self.H,min(1.,self.guard.gate*1.1))*bound((1.75-age*DT)*1.8,0.,1.)
        # Differential leg extension creates a support exchange when stance-side
        # roll blocks the opposite foot. Keep the foot pitch nearly level.
        r=h*sat(lateral-sat(lateral,.055),.13)
        delta=np.zeros(15);sp=math.cos(self.phase)
        for i,lr in ((0,1.),(6,-1.)):
            flex=lr*r*knee-brake*max(0.,sp*lr)**2*h
            y=hip*r
            add=cross*max(0.,-lr*sat(lateral,.15))*lr*h
            delta[i]=-.49*flex;delta[i+3]=flex;delta[i+4]=-.51*flex
            delta[i+1]=-y-add;delta[i+5]=.12*y+add
        self.actor.base.correct_observer(e,delta);out[:15]+=delta
        return out
    def preview(self,choice,e,v,w,cue,age,horizon):
        g=nominal(); m=g.model
        d,torso=predictor();mj.mj_resetData(m,d)
        d.qpos[:]=e.data.qpos; d.qvel[:]=e.data.qvel
        state=SimpleNamespace(data=SimpleNamespace(qpos=d.qpos,qvel=d.qvel),dt=DT)
        agent=deepcopy(self);agent.selected=choice
        o=agent.tracker
        # Short persistence prior from measured momentum, no oracle schedule.
        # The command and gesture are held, no privileged preview of a switch.
        if o.strength>.014:
            a=m.body_subtreemass[1]*.65
            d.xfrc_applied[torso,:2]=(o.dx*a/DT,o.dy*a/DT)
            o.jx+=o.dx;o.jy+=o.dy
        stop=agent.guard.root.base
        peak=energy=pos=0.
        last=g.stand.copy() if o.previous is None else o.previous[2]
        prev=d.qpos[:2].copy();sample=0;heading=0.;rate=0.
        for j in range(horizon):
            out=agent.step(state,v,w,cue,age+j)
            d.ctrl[:]=np.clip(g.stand+np.clip(out,-1.5,1.5),g._lo,g._hi)
            energy+=np.square(d.ctrl[:12]-last[:12]).sum()
            last=d.ctrl.copy()
            mj.mj_step(m,d,nstep=10)
            if j==0:d.xfrc_applied[torso,:2]=0.
            q=d.qpos;u=d.qvel
            a,b,c,f=q[3:7];angle=2.*math.hypot(b,c)
            if q[2]<.585 or angle>.63 or not math.isfinite(angle):return 500.+horizon-j
            peak=max(peak,angle)
            if j%3==0 or j+1==horizon:
                theta=math.atan2(2.*(a*f+b*c),1-2.*(c*c+f*f))
                heading=abs(math.remainder(stop.theta-theta,2.*math.pi))
                error=math.hypot(stop.rx-q[0],stop.ry-q[1])
                sample+=1
                pos+=5.*error+2.*angle+1.5*heading+.15*math.hypot(*u[3:5])
            if j==horizon-21:prev=q[:2].copy()
        speed=(q[:2]-prev)/.4
        deviation=math.hypot(speed[0]-v*math.cos(stop.theta),speed[1]-v*math.sin(stop.theta))
        return (pos/sample+3.5*peak+9.*error+3.9*heading+1.9*deviation+
                2.*angle+.12*math.hypot(*u[3:5])+.21*energy+.012*(choice!=1))
    def choose(self,e,v,w,cue,age):
        H=68
        scores=[]
        for j in range(len(self.menu)):
            scores.append(self.preview(j,e,v,w,cue,age,H))
        k=int(np.argmin(scores))
        self.decisions.append([self.clock,age,k,scores])
        self.selected=k
    def act(self,e,v=0.,w=0.,cue=0):
        self.clock+=1
        age=self.tracker.measure(e)
        if age==1:self.selected=1
        if age==4 and self.style in ('repeat','single'):self.choose(e,v,w,cue,age)
        if self.style in ('late','initial') and age==6:self.choose(e,v,w,cue,age)
        if self.style in ('repeat','late','initial') and age in (15,30):
            q=e.data.qpos;u=e.data.qvel
            if math.hypot(q[4],q[5])>.061 or math.hypot(u[3],u[4])>1.0:
                self.choose(e,v,w,cue,age)
        out=self.step(e,v,w,cue,age)
        if self.style=='initial' and 0<age<=5:
            a,b,c,d=e.data.qpos[3:7];co=1-2*(c*c+d*d);si=2*(a*d+b*c)
            obs=self.tracker
            gain=min(2.5,5./age)
            x=sat((obs.jx*co+obs.jy*si)*gain,.32)
            y=sat((obs.jy*co-obs.jx*si)*gain,.32)
            change=np.zeros(15)
            for i,sign in ((0,1.),(6,-1.)):
                up=max(0.,sign*math.cos(self.phase))
                bend=-.19*y*sign
                change[i]=-.49*bend-.082*up*x
                change[i+1]=.12*y*up
                change[i+3]=bend
                change[i+4]=-.51*bend+(.34+.082*up)*x
                change[i+5]=-(.40+.12*up)*y
            self.actor.base.correct_observer(e,change)
            out[:15]+=change
        self.tracker.record(e,out)
        return out
