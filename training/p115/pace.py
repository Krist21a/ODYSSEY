"""Experimental wider speed envelope, derived from the frozen P1.7E flow and combo controller.
Bindings are local to the controller instance; the P1.13 classes remain untouched.
"""
if __package__: from . import walk
else: import walk
from flow import bound,Balance,math,sat
import combo,numpy as np
class FastPace(combo.Pace):
    def reference(self,e,v,w):
        p=self.pf;q=e.data.qpos;u=e.data.qvel;dt=e.dt
        a,b,c,d=q[3:7]
        yaw=math.atan2(2*(a*d+b*c),1-2*(c*c+d*d))
        ca=math.cos(yaw);sa=math.sin(yaw)
        if self.th is None:
            self.th=yaw
            self.rx=q[0];self.ry=q[1]
        dx=self.rx-q[0];dy=self.ry-q[1]
        X=dx*ca+dy*sa;Y=dy*ca-dx*sa
        self.goal=self.th
        self.rx+=v*dt*math.cos(self.th+.5*w*dt)
        self.ry+=v*dt*math.sin(self.th+.5*w*dt)
        self.th+=w*dt
        self.vcmd+=.130*(v-self.vcmd);self.wcmd+=.135*(w-self.wcmd)
        start=abs(v)+abs(w)>.0001
        self.active+=.105*(float(start)-self.active)
        # Filtered sensor innovation. A short step is safer under rapid rotation or a loss of balance.
        dev=math.hypot(u[0]*ca+u[1]*sa-self.vcmd,u[1]*ca-u[0]*sa)
        turn=abs(self.wcmd)
        danger=bound(max((dev-.245)*6.,(math.hypot(b,c)-.056)*26.,(abs(u[4])-1.2)*.66),0.,1.)
        self.stress=max(self.stress*.916,danger)
        period=bound(p[0]-self.tempo115*(max(v,self.vcmd,.18)-.20)-max(0.,p[22])*turn,.259,.478)
        period-=bound(p[23],.09,.235)*self.stress
        self.tau=bound(self.tau+(.44 if period<self.tau else .096)*(period-self.tau),.211,.505)
        T=self.tau;g=self.base.p
        g[0]=min(T,.40)
        # P1.6 clips the period at 0.4 s. The external phase advance permits slower natural walking.
        if (start or self.base.start) and T>.40:
            self.base.phase+=math.pi*dt*(1/T-1/.40)
        g[3]=p[3]*T/g[0]
        g[18]=1.22*T/g[0]
        g[1]=bound(p[1],.165,.34)+self.stress*.087
        g[2]=bound(p[2],.17,.38)+.035*self.stress
        dv=sat(p[8]*(X-.142*self.vcmd),.086)
        vc=bound(v*(p[6]+p[7]*(v-.2)+.095*turn)+dv,.055,self.limit115) if v else 0.
        wc=w+sat(p[9]*Y,.12)+getattr(self,'omega115',0.) if start else 0.
        out=Balance.act(self,e,vc,wc)
        ph=self.base.phase;s=math.sin(ph);c=math.cos(ph)
        ready=bound(self.base.t/.70,0.,1.)
        ready=ready*ready*(3.-2.*ready)
        self.arms+=.126*((min(.34,v) if start else 0.)-self.arms)
        swing=bound(p[16],.39,.80)*self.arms
        arc=self.active*(1.-.55*self.stress)
        out[13]+=p[18]*arc*c
        for j,(i,k,lr) in enumerate(((0,15,1.),(6,22,-1.))):
            h=max(0.,c*lr)
            side=lr*s
            self.inward[j]+=.22*h*(arc-self.inward[j])
            adduct=-lr*bound(p[13],0.,.052)*self.inward[j]
            out[i+1]+=adduct
            out[i+5]-=adduct
            z=arc*h*h
            extra=z*(-2.*side*p[11]+p[14])
            lead=(extra-self.last_extra[j])/dt
            self.last_extra[j]=extra
            out[i]-=.5*(extra+.049*lead)
            out[i+3]+=extra+.012*lead
            out[i+4]-=.5*extra+p[12]*z*(.26+1.7*side)
            # Relaxed elbows, delayed forearms and slightly different shoulder roll at toe-off.
            out[k]=-.064*ready+lr*swing*math.sin(ph-.11)
            out[k+1]=lr*(-.046*ready+.012*arc*math.cos(2*ph-.55))
            out[k+2]=lr*(-.053*ready+.020*arc*side)
            out[k+3]=-.083*ready+lr*.48*swing*math.sin(ph-.57)
            out[k+4]=lr*.044*ready+.022*arc*math.sin(ph-.34)
            out[k+5]=.020*arc*lr*c
        return out


    def act(self,e,v,w):
        z=self.z
        if self.th is not None:
            q=e.data.qpos
            err=(self.ry-q[1])*math.cos(self.th)-(self.rx-q[0])*math.sin(self.th)
            self.anticip+=.23*(err-self.anticip)
        # Keep the desired heading tied to the operator command even while correcting foot placement.
        theta=self.th
        if theta is not None:self.th+=sat(z[24]*w+z[25]*self.anticip,.15)
        self.pf[0]=self.home[0]+z[27]*bound((self.vcmd-.21)/.09,0.,1.)-max(0.,z[28])*self.stress
        self.pf[20]=self.home[20]
        self.base.p[6]=self.home[20]+.25*z[26]*bound((self.vcmd-.20)/.13,0.,1.)
        if theta is not None:rx=self.rx;ry=self.ry
        out=self.reference(e,v,w)
        if theta is not None:
            self.th=theta+w*e.dt
            self.rx=rx+v*e.dt*math.cos(theta+.5*w*e.dt)
            self.ry=ry+v*e.dt*math.sin(theta+.5*w*e.dt)
        return out

class Extended(walk.Controller):
    def __init__(self,parameters=None):
        super().__init__(walk.params() if parameters is None else parameters[:15])
        self.pace.__class__=FastPace
        self.pace.limit115=.60 if parameters is None else parameters[15]
        self.pace.tempo115=.6 if parameters is None else parameters[16]
