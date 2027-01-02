"""Continuous start/turn/stop adaptation for P1.9. No route metadata or future preview."""
from stride19 import Controller as Stride,LOW,HIGH
from space19 import *
from flow import bound
# Quiescent duration shift, loading time, curve urgency, high-frequency response, 
# speed calibration, width, body sway and lead, swing dorsiflexion / extension.
INIT=np.array([.028,.095,.23,.14, .28,.25,.42, .0,.0,.0,.0,.0, -.004, .00,.0,.0,.0,.0,.0,.0,.0,.0])
SCALE=np.array([.027,.034,.06,.075,.18,.14,.26,.04,.047,.008,.04,.07,.009,.105,.007,.015,.014,.021,.016,.023,.09,.085])
BASE=np.load(RUN/'strideA/best.npy')
class Controller(Stride):
    def __init__(self,p=None):
        super().__init__(BASE,'paired')
        a=self.tune=INIT if p is None else p
        z=self.p
        z[0]+=a[0];z[3]+=a[6];z[12]+=a[9]
        z[15]+=a[12];z[4]+=a[13];z[5]+=a[14]
        z[28]+=a[15];z[29]+=a[16];z[17]+=a[17];z[18]+=a[18];z[10]+=a[19]
        z[31]+=a[21]
        self.normal=np.clip(z,LOW,HIGH)
        self.p=self.normal.copy()
        self.eff=self.pace.gait.p[10]
        self.nominal=self.guard.lo.copy()
        self.effort=self.turning=self.brake=self.duration=self.quiet=0.
        self.demand=0.
    def act(self,e,v=0.,w=0.,cue=0):
        t=self.tune
        on=float(abs(v)+abs(w)>.0001)
        self.quiet=0. if on else self.quiet+DT
        self.duration=self.duration+DT if on else 0.
        self.turning+=.135*(min(1.1,abs(w)*4.6)-self.turning)
        self.demand+=.116*(float(cue!=0)-self.demand)
        self.effort+=(bound(t[1],.033,.24) if on else bound(t[2],.065,.49))*(on-self.effort)
        h=self.guard.gate
        turn=self.turning
        # Allow a quicker step when turning, reaching while walking or recovering.
        shorten=bound(t[3],-.1,.42)*turn+bound(t[4],-.14,.76)*self.demand*.56+bound(t[5],0.,.83)*h
        self.active=self.effort*bound(1.-shorten,.21,1.)
        self.pace.gait.p[10]=self.eff*(1.+t[7]*self.active+t[8]*self.demand)
        self.p[6]=bound(self.normal[6]+t[10]*self.demand,.74,1.32)
        self.p[7]=bound(self.normal[7]+t[11]*turn,.72,1.31)
        self.guard.lo[2:4]=self.nominal[2:4]*(1.+t[20]*turn)
        action=self.call.act(e,v,w,cue)
        self.phase=self.actor.phase
        return action
