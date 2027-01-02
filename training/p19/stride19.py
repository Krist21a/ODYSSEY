"""Speed and state dependent gait phase extension on top of the P1.8 motion policy."""
from space19 import *
from cadence import Controller as LegacyClock
from flow import bound
# Step time / adaptation. Sway and lag. Stride shape and knee. Lateral feedback.
INIT=np.array([.586,.32,.13,.90, 1.18,.001,1.045,1.,.0, .261,.267,.0,.0,1.,1.,
               .0,.0,.0,.0,.0, .0,.0,.0,.0,.0,.0,.0,.0])
SCALE=np.array([.026,.17,.11,.21,.15,.009,.096,.072,.18,.032,.041,.018,.017,.18,.18,
                .010,.006,.034,.014,.027,.019,.018,.025,.016,.012,.027,.016,.065])
LOW=np.array([.46,-.12,0.,.15,.72,-.039,.7,.77,-.7,.185,.18,-.065,-.047,.41,.47,
              -.036,-.026,-.09,-.055,-.085,-.055,-.067,-.070,-.067,-.048,-.07,-.041,-.22])
HIGH=np.array([.68,.92,.45,1.49,2.35,.043,1.37,1.37,.7,.34,.37,.065,.055,1.73,1.67,
               .036,.026,.100,.055,.085,.064,.069,.08,.059,.042,.071,.041,.22])
INIT=np.r_[INIT,.048,.023,.042,.076]
SCALE=np.r_[SCALE,.025,.014,.022,.073]
LOW=np.r_[LOW,.012,-.019,-.044,-.145]
HIGH=np.r_[HIGH,.132,.098,.093,.32]
HUMAN=np.load(RUN/'target.npy')
def human_angles(phase):
    u=phase*(512./(2.*math.pi));i=math.floor(u)
    return HUMAN[i%512]+(u-i)*(HUMAN[(i+1)%512]-HUMAN[i%512])
@lru_cache(maxsize=1)
def policy():
    return np.load(RUN/'chosen.npy')
class StepClock(LegacyClock):
    def act(self,e,v,w):
        driver=self.driver
        p=driver.p;g=driver.pace
        leg=self.p
        h=driver.guard.gate
        safety=max(h,g.stress)
        # The previous policy has already accounted for the 0.4 s clock limit.
        # Replace the excess phase increment exactly; never rewind an executed step.
        nominal=g.tau
        request=p[0]-p[1]*(max(g.vcmd,.14)-.207)-p[2]*abs(g.wcmd)
        request=bound(request,.43,.68)
        active=driver.active
        blend=active*max(0.,1.-safety*p[3])
        want=nominal+blend*(request-nominal)
        self.period+= (.42 if want<self.period else .147)*(want-self.period)
        T=max(nominal,self.period)
        k=bound((T-nominal)/.162,0.,1.27)
        if self.start or (abs(v)+abs(w)>.001):
            self.phase+=math.pi*e.dt*(1./T-1./nominal)
        leg[3]*=T/nominal*(1.+(p[6]-1.)*k)
        leg[18]*=T/nominal*(1.+(p[7]-1.)*k)
        leg[4]*=1.+k*(p[4]-1.)
        leg[13]+=k*p[5]
        leg[1]+=k*(p[9]-.29968)
        leg[2]+=k*(p[10]-.26462)
        leg[6]+=k*p[11]
        leg[24]+=k*p[12]
        driver.timing=(T,k)
        action=super().act(e,v,w)
        ph=self.phase;c=math.cos(ph);s=math.sin(ph)
        scale=k*self.a
        for j,d in ((0,1.),(6,-1.)):
            a=max(0.,d*c);front=s*d
            lat,foot,knee,torso=human_angles(ph+(.0 if j==0 else math.pi))
            x=scale*(p[17]*a*a*front+p[18]*math.sin(2.*ph)*d)
            flex=scale*(p[19]*a*a*front+p[20]*max(0.,-d*c)**2)
            flex+=knee*scale*p[30]
            y=scale*(d*p[15]+p[16]*math.cos(ph*3.))
            if j==0:action[12]+=scale*p[31]*torso
            action[j+4]-=scale*foot*(p[28] if foot>0 else p[29])
            action[j]+=-.49*flex-x
            action[j+3]+=flex
            action[j+1]+=y;action[j+5]-=y
            action[j+4]+=-.51*flex+x+scale*(p[21]*a*a*front+p[22]*a*a+p[23]*front)
        action[12]+=scale*p[24]*s
        action[13]+=scale*p[25]*c
        action[14]+=scale*p[26]*math.cos(2.*ph)
        return action
class Controller:
    def __init__(self,p=None,mode='stride'):
        self.p=z=np.clip(policy() if p is None else p,LOW,HIGH)
        self.actor=actor18.Controller()
        self.guard=self.actor.base.base
        self.pace=g=self.guard.pace
        g.lo19=g.p.copy()
        self.guard.lo[2:4]*=z[13]
        self.guard.lo[:2]*=z[14]
        g.gait.p[10]*=1.+z[27]
        g.pf[7]+=z[8]
        clock=StepClock(g.base.p)
        clock.__dict__.update(g.base.__dict__)
        self.phase=clock.phase
        clock.driver=self;clock.period=g.tau
        g.gait.base=g.base=clock
        self.timing=(.39,0.)
        self.active=0.
        self.call=self.actor
        if mode=='paired':
            import coordination
            self.call=coordination.Controller(actor=self.actor)
    def act(self,e,v=0.,w=0.,cue=0):
        go=abs(v)+abs(w)>.0001
        self.active+=(.13 if go else .249)*(float(go)-self.active)
        action=self.call.act(e,v,w,cue)
        self.phase=self.actor.phase
        return action
