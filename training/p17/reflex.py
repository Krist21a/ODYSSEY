"""Body-frame feedback on an alternating gait. No push schedule or terrain metadata."""
import math
import numpy as np
from lab import move,params
DEFAULT=np.array([.74,.25,.77,.21, .032,.045, .014,.022,.066,.38,.46, .085, .034,.042, .085,.60,1.10,.88,.15,.0,.0,.0])
SIGMA=np.array([.26,.10,.29,.12,.018,.022,.014,.020,.020,.18,.20, .026,.020,.018, .044,.21,.48,.35,.11,.058,.032,.026])
def sat(x,b):return min(b,max(-b,x))
def dead(x,b):return x-min(b,max(-b,x))
class Controller:
    def __init__(self,p=None):
        self.p=DEFAULT if p is None else p
        self.gait=move.Controller(params('p16'))
        self.vx=self.vy=self.cv=self.cw=self.yaw=self.goal=self.sway=self.drift=self.lag=0.
        self.px=self.py=self.aux=0.
        self.started=False
        self.x=[0.,0.];self.y=[0.,0.];self.past=[(0.,0.)]*2
    def act(self,e,v,w):
        (hp,hv,rp,rv,dx,dy,dp,dr,lead,lean,side,cap,stiff,foot,raise_,pitch,kturn,kline,integral,roll,bias,reach)=self.p
        q=e.data.qpos;vel=e.data.qvel;dt=e.dt
        a,b,c,d=q[3:7]
        theta=math.atan2(2*(a*d+b*c),1.-2*(c*c+d*d))
        if not self.started:self.yaw=theta;self.goal=theta;self.started=True
        self.yaw=theta
        self.goal+=w*dt
        # Filter ideal velocity and reference through compatible time constants.
        cy,sy=math.cos(theta),math.sin(theta)
        ux=vel[0]*cy+vel[1]*sy;uy=vel[1]*cy-vel[0]*sy
        self.vx+=.245*(ux-self.vx);self.vy+=.195*(uy-self.vy)
        self.cv+=.075*(v-self.cv);self.cw+=.080*(w-self.cw)
        self.drift=sat(self.drift+uy*dt,.28)
        self.lag=sat(self.lag+(v-ux)*dt,.22)
        ey=sat(self.goal-theta-.18*self.cw,.72)
        fb=sat(kturn*ey-kline*self.drift, .39) if v or w else 0.
        act=self.gait.act(e,max(0,v+sat(integral*self.lag,.07)) if v else 0., w+fb)
        phase=self.gait.base.phase
        # Pitch and negative roll both point in the direction of a fall.
        sx=2*(a*c-b*d)+bias*self.cv
        sy=-2*(a*b+c*d)
        vx=self.vx-self.cv;vy=self.vy
        ex=hp*dead(sx,max(0,dp))+hv*dead(vx,max(0,dx))
        ey=rp*dead(sy,max(0,dr))+rv*dead(vy,max(0,dy))
        cap=max(.042,min(.21,cap))
        self.px+=.48*(sat(ex,cap)-self.px);self.py+=.48*(sat(ey,cap)-self.py)
        c=math.cos(phase);s=math.sin(phase)
        mag=min(1.,math.hypot(self.px,self.py)/.078)
        for j,(i,sign) in enumerate(((0,1.),(6,-1.))):
            up=max(0.,sign*c)
            # Swing-foot correction. Retain the offset through landing, release on unloading.
            self.x[j]+=(self.px-self.x[j])*(.57*up+.035)
            self.y[j]+=(self.py-self.y[j])*(.57*up+.035)
            x=self.x[j]*(.62+.38*sign*s)/.617
            y=self.y[j]*(.62+.38*sign*s)/.617
            k=up*up*mag*raise_
            x0,y0=self.past[j]
            self.past[j]=x,y
            act[i]-=x+(x-x0)*lead/dt+.49*k
            act[i+1]+=y+(y-y0)*lead/dt
            act[i+3]+=k
            act[i+4]+=x-.51*k+sat(lean*self.px,.068)
            act[i+5]+=-y-sat(side*self.py,.054)
            act[i+2]+=sign*reach*mag*s
            act[i+3]+=sign*roll*self.py
        act[14]+=pitch*self.px
        act[13]-=stiff*10*self.py
        act[12]+=foot*10*self.py
        return act
