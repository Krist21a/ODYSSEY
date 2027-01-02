"""P210. MuJoCo, only 29 actuator commands, all contact logic at 500 Hz.
A template is an independently recorded P203 or P204 traversal of an unlocked
standard reference fixture. It supplies the 29 motor targets, not poses.
"""
from base210 import *
import time

class Trip(Exception):pass
class Sim:
    def __init__(self,c,src):
        self.c=c
        with np.load(src) as inp:
            self.commands=inp['ctrl'];self.phases=inp['phase']
            # A calibrated clock along the independently frozen, normal-load demonstrator.
            k=np.flatnonzero(inp['contacts2'][:,1]>.10)
            self.touch=round(k[0]/10) if len(k) else None
            self.lever=np.flatnonzero(self.phases=='lever')[0]
            self.release=np.flatnonzero(self.phases=='release')[0]
            self.withdraw=np.flatnonzero(self.phases=='lower')[0]
        assert self.touch and self.touch>self.lever+10 and self.release>self.touch
        self.m,self.d,self.mon,self.feet,self.x,self.y=config(c)
        self.wrist=[self.m.body(n+'_wrist_yaw_link').id for n in ('left','right')]
        self.rows=[];self.sub=[];self.features=[];self.maxt=0.
        self.save('init');self.note()
        for k in range(1,self.touch-8+1):
            self.tick(self.commands[k],self.phases[k])
        self.i=float(self.touch-8)
        self.start=self.d.time;self.guard=False
    def save(self,stage):
        d=self.d
        self.rows.append((d.qpos.copy(),d.qvel.copy(),d.ctrl.copy(),str(stage),
            feet_down(self.m,d,self.feet),d.xpos[self.wrist].copy(),d.subtree_com[1].copy(),d.actuator_force.copy()))
    def note(self):
        a=self.mon
        self.sub.append((a.fd,a.fl,a.door,a.lever,a.opened,a.power))
    def tick(self,u,stage):
        m,d,a=self.m,self.d,self.mon
        d.ctrl[:]=u
        for _ in range(10):
            mj.mj_step(m,d);a.step(d);self.note()
        mj.mj_fwdPosition(m,d);self.save(stage)
        # Independent simulator hard stop, never supplied as an estimator input.
        if getattr(self,'guard',False) and (a.peak_l>20 or a.imp_l>2.5 or tilt(d.qpos)>.23 or d.time-self.start>2.4):
            self.guard=False;raise Trip()
        assert not d.warning.number.any() and not d.xfrc_applied.any() and not d.qfrc_applied.any()
    def fork(self):
        b=copy.copy(self);b.d=copy.copy(self.d);b.mon=copy.copy(self.mon)
        b.mon.events=self.mon.events.copy();b.mon.wrench=self.mon.wrench.copy()
        b.rows=self.rows.copy();b.sub=self.sub.copy();b.features=self.features.copy()
        return b
    def at(self,v):
        j=int(v);alpha=v-j
        return self.commands[j]+(self.commands[min(j+1,len(self.commands)-1)]-self.commands[j])*alpha
    def observe(self):
        d=self.d
        # No object qpos or qvel, force, body position, contacts, future events or scenario.
        # Joint tracking residual and joint velocities at the arm and trunk.
        x=np.r_[d.ctrl[22:]-d.qpos[29:36],d.qvel[28:35],d.qvel[3:6],d.ctrl[12:15]-d.qpos[19:22]]
        self.features.append((d.time,x.copy(),self.mon.fl))
    def advance(self,speed,stage):
        self.i+=speed
        self.tick(self.at(self.i),stage)
        self.observe()
    def inspect(self,n=12,speed=.5,stage='probe'):
        for k in range(n):self.advance(speed,stage)
    def press(self,depth=.020):
        # Damped least squares local hand Jacobian, fixed actuator offsets,
        # no pose writes. Taper the correction as the hand withdraws.
        J=np.zeros((3,self.m.nv))
        mj.mj_jac(self.m,self.d,J,None,self.d.geom_xpos[self.m.geom('right_palm').id],self.wrist[1])
        A=J[:,28:35];delta=A.T@np.linalg.solve(A@A.T+.003*np.eye(3),np.array([depth,0.,0.]))
        delta=np.clip(delta,-.10,.10)
        lo,hi=self.m.actuator_ctrlrange.T
        i0=self.i
        def play(alpha,k,phase):
            u=self.at(k);u[22:]+=alpha*delta
            self.tick(np.clip(u,lo,hi),phase)
        while self.i+.85<self.release:
            self.i+=.85
            play(servo.slow((self.i-i0)/(self.release-i0)),self.i,'press')
        for n in range(6):play(1.,self.release-1,'hold')
        self.guard=False
        for k in range(self.release,len(self.commands)):
            play(1.-servo.slow((k-self.release)/14),k,self.phases[k])
    def ramp(self,action):
        # No goal changes to the object. Blend the actuator retreat smoothly into
        # the second half of release, avoiding the fully extended motor target on reject.
        if action!='reject':
            v={'press':1.,'gentle':.67,'deep':.83}[action]
            while self.i+v<self.release:
                self.advance(v,'press')
            if action=='deep':
                self.inspect(9,0.,'press')
        pos=self.d.ctrl.copy()
        if action=='reject':
            j=self.release+round(.54*(self.withdraw-self.release))
            for n in range(1,22):
                self.tick(pos+(self.commands[j]-pos)*servo.slow(n/21),'retreat')
            j+=1
        else:j=self.release
        self.guard=False
        for k in range(j,len(self.commands)):
            self.tick(self.commands[k],self.phases[k])
    def score(self):
        q,v,u,phase,down,wrist,com,motor=map(np.asarray,zip(*self.rows))
        s=np.array(self.sub);m=self.mon
        stable=bool(max(map(tilt,q[-50:]))<.15 and np.mean(down[-50:].any(2).all(1))>=.96 and np.linalg.norm(v[-50:,:2],axis=1).max()<.085)
        clear=bool(s[-500:,:2].max()<.1 and wrist[-50:,:,0].max()<self.x-.055)
        fallen=any(map(fall,q))
        r=dict(peak=m.peak_l,impulse=s[:,1].sum()*.002,max_angle=s[:,3].max(),
            power=bool(m.power),stable=stable,clear=clear,fall=bool(fallen),contact=bool(m.touched_l),
            success=bool(m.power and stable and clear and not fallen),
            duration=round(self.d.time,4),power_t=m.t_on,door=bool(m.opened))
        return r
