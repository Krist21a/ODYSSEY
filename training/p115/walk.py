"""P1.15. Causal phase-conditioned CMU residual over a frozen P1.13 controller."""
from pathlib import Path
import sys, math, numpy as np
from functools import lru_cache
D115=Path(__file__).resolve().parent
sys.path.insert(0,str(D115.parent/'p113'))
from weight13.transfer import Controller as Prior115
from policy113 import STAND
# duration and speed slope, adduction, roll timing, sway, propulsion, flexion, knee, sole,
# shoulder blend, waist rotation, arm advance, hip axial counter-rotation, speed feed, step knee
INIT115=np.array([.038,-.06,-.008,-.003,-.018,.038,-.016,.079,.042,.48,.18,.16,.16,.12,-.01])
SCALE115=np.array([.021,.082,.005,.003,.05,.049,.014,.037,.027,.14,.13,.19,.13,.11,.025])
LO115=np.array([0.,-.185,-.020,-.012,-.15,-.056,-.055,.015,.0,.10,.025,-.21,-.06,0.,-.087])
HI115=np.array([.104,.14,.003,.007,.16,.21,.04,.205,.156,.90,.49,.57,.45,.44,.055])
@lru_cache(maxsize=1)
def wave():
    with np.load(D115/'run/teacher.npz') as z:return z['wave']
def params():
    with np.load(D115/'run/frozen.npz') as z:return z['params']
class Controller(Prior115):
    def __init__(self,params115=None):
        super().__init__()
        self.c115=p=np.clip(params() if params115 is None else params115,LO115,HI115)
        self.ref115=wave()
        self.rest115=self.normal.copy()
        self.fade115=self.cmd115=self.arm115=0.
        self.res115=np.zeros(29)
    def act(self,e,v=0.,w=0.,cue=0):
        p=self.c115
        self.cmd115+=.12*(v-self.cmd115)
        u=max(0.,min(1.,(self.cmd115-.09)/.12))
        stability=max(0.,1.-max(self.guard.gate*.87,self.risk,self.pace.stress*.62))
        want=u*(1.-min(.80,abs(w)*2.4))*stability
        if 0<self.tracker.age<=30:want*=.16
        self.fade115+=(.078 if want>self.fade115 else .21)*(want-self.fade115)
        self.arm115+=.17*((0. if cue else 1.)-self.arm115)
        h=self.fade115
        # Step time, swing and stance gains in the existing measured-state clock.
        n=self.rest115
        for j,k in ((0,0),(1,1),(15,2),(5,3),(4,4),(6,5),(9,6),(10,14)):
            self.normal[j]=self.p[j]=n[j]+h*p[k]
        self.normal[6]+=h*p[13]*min(1.,max(0.,(self.cmd115-.328)/.14))
        out=super().act(e,v,w,cue)
        # Signed right and left limb channels. Blend in on foot clearance and
        # fade out before terminal correction, gestures and balance recovery.
        r=self.res115
        if h<1.e-5 and np.abs(r).max()<1.e-6:return out
        phase=self.phase*512/(2*math.pi)
        def sample(f):
            j=math.floor(f);return self.ref115[j%512]+(f-j)*(self.ref115[(j+1)%512]-self.ref115[j%512])
        teacher=sample(phase+6.);armref=sample(phase+p[11]*512/(2*math.pi))
        z=np.zeros(29)
        for b,k,a in ((0,0,15),(5,6,22)):
            dk=p[7]*teacher[b]
            z[k]=-.49*dk;z[k+3]=dk
            z[k+4]=-.51*dk-p[8]*teacher[b+1]
            z[k+2]=p[12]*teacher[b+4]
            desired=-.028+armref[b+2]*(.40+self.cmd115)
            z[a]=self.arm115*p[9]*(desired-STAND[a]-out[a])
            z[a+3]=self.arm115*p[9]*(-.125+.50*armref[b+3]-out[a+3])
        z[12]=p[10]*teacher[10]*self.arm115
        r+=.42*(h*z-r)
        out+=r;self.actor.base.correct_observer(e,r[:15]);self.tracker.record(e,out)
        return out
