"""Terminal stance preview using current position, actor phase and filtered velocity only."""
import math
try:
    from core207 import State,smooth
except ImportError:
    from p207.core207 import State,smooth

class BrakeState(State):
    mode=7
    def __init__(self,c):
        super().__init__(c)
        self.entry=None;self.forecast=None;self.mode=c.get('brake_mode',self.mode)
    def sense(self,q,u,prev,i,phase=None):
        x=self.preview(q,u,prev,i,phase)
        if self.mode>=8:
            # Virtual lateral capture offset as a navigation correction.
            # Positive horizon anticipates ongoing weight transfer, fading to zero.
            h={8:.05,9:.12,10:.20,11:-.1}.get(self.mode,0.)
            g=smooth((.36-(self.c['dist']-q[0]))/.25)
            if self.stop>=0:g*=1.-smooth((i-self.stop)/26.)
            x[11]-=g*7*h*self.lp[1]
        return x
    def preview(self,q,u,prev,i,phase=None):
        active=self.stop<0 and i>60
        x=super().sense(q,u,prev,i,phase)
        if not self.mode or not active:return x
        left=self.c['dist']-q[0]
        if left>.70:return x
        # 0.5–0.7 m of preview. Correct the velocity reference and brake channel
        # together, keeping the actor phase and every actual actuator untouched.
        v=self.c['request'];p=self.p;vx,vy=self.lp[:2]
        if self.mode>=4 and left>.055:
            gain={4:.35,5:.7,6:-.4,7:1.25,12:.7,13:1.25,14:.7,15:1.6}.get(self.mode,.7)
            vref=v*(1-.6*x[21])
            adv=max(-.09,min(.10,(vx-vref)*gain))
            a=smooth((.47-left+adv)/.44)
            delta=a-x[21];x[21]=a
            x[46:58]+=x[28:40]*delta
            x[19]=v*2.5*x[17]*(1.-.65*a)
        if left>.076:return x
        if self.entry is None:self.entry=i
        # Stationary coasting travel differs by swing phase. Per-phase bins
        # from the calibration rollouts index expected distance and lateral cost.
        omega=8.
        vx=max(.105,min(.31,vx))
        low=.001
        horizon=min(27,int(max(1,(left+.003)/(.02*vx)+3)))
        best=1000.;target=0
        weights={1:(1.,1.),2:(.6,1.5),3:(1.5,.45),12:(.6,1.5),13:(.6,1.5),14:(1.4,.8)}.get(self.mode,(1.,1.))
        for h in range(horizon+1):
            ph=(p+omega*.02*h)%(2*math.pi)
            dr=left-.02*h*vx
            if h and dr<low:break
            k=int(ph*8/math.pi)
            coast=(.8,-.4,-.5,.8,2.,4.4,5.3,4.5,3.2,.3,-1.3,.7,2.,2.2,2.4,1.8)[k]
            sway=(2.5,2.6,2.8,2.7,3.2,4.8,6.4,6.8,6.1,5.6,5.1,3.9,3.,2.5,2.4,2.6)[k]
            back=(12,16,14,10,12,4,2,4,4,28,41,24,14,9,7,9)[k]
            un=(0,0,.5,.8,.17,.82,1,1,1,.36,.3,.93,.24,0,0,0)[k]
            miss=abs(100*dr-coast)
            risk=(3. if k in (6,7,10) else 0.)
            s=weights[0]*miss+weights[1]*(.55*sway+.9*un+.055*back)+risk+.03*h
            if s<best:best=s;target=h
        if target<=0 or left<=low or i-self.entry>26:
            self.stop=i;x[19]=0.
            self.forecast=(p%(2*math.pi),vx,vy,left)
        else:
            self.stop=-1
            x[19]=v*2.5*x[17]*(1.-.65*x[21])
        return x
