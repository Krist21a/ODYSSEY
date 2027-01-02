"""Velocity-dependent step period, swing shaping and paired arm/torso motion."""
from local import *
from reflex import Controller as Balance,sat
from functools import lru_cache
# Slow period, support knee, swing flexion, step gain, lateral transfer, roll phase,
# feed, curve feed, longitudinal and lateral tracking, turn gain, knee lead, heel, width,
# late swing extension, ankle bias, shoulder, pelvis, sway, hip roll and speed.
INIT=np.array([.389,.275,.233,.908,-.024,.010, 1.02,.29,.74,.8,.84,
               .013,.012,.006,.003,-.029, .60,-.042,.006,.93, .194, .078,.138, .131])
SCALE=np.array([.023,.033,.045,.075,.011,.009, .065,.4,.62,.88,.125,
               .025,.013,.012,.018,.009, .14,.026,.013,.25, .037, .020,.115,.041])
def bound(x,m,M):return min(M,max(m,x))
@lru_cache(maxsize=1)
def default():
    return np.load(RUN/'flow'/'best.npy')
class Controller(Balance):
    def __init__(self,p=None):
        self.pf=z=default() if p is None else p
        gains=params('mixed').copy()
        gains[18]=.0
        gains[2:4]*=z[19]
        gains[16]=1.58
        super().__init__(gains)
        self.base=self.gait.base
        g=self.base.p
        g[1]=bound(z[1],.165,.34);g[2]=bound(z[2],.17,.38)
        g[4]=z[4];g[6]=z[20];g[13]=z[5];g[15]=z[21];g[17]=z[17];g[21]=.024;g[24]=z[15]
        self.base.phase=-1.19
        self.gait.p=self.gait.p.copy()
        self.gait.p[:2]*=1.26
        self.gait.p[2:4]*=bound(z[10],.51,1.25)
        self.gait.p[10]=1.
        self.th=None
        self.prev=0.
        self.tau=.39
        self.arms=self.vcmd=self.wcmd=self.stress=self.active=0.
        self.inward=[0.,0.]
        self.last_extra=[0.,0.]
    def act(self,e,v,w):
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
        period=bound(p[0]-.60*(max(v,self.vcmd,.18)-.20)-max(0.,p[22])*turn,.259,.478)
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
        vc=bound(v*(p[6]+p[7]*(v-.2)+.095*turn)+dv,.055,.393) if v else 0.
        wc=w+sat(p[9]*Y,.12) if start else 0.
        out=super().act(e,vc,wc)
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
