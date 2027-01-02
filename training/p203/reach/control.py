"""Active trunk and lower-body reach residual. No direct writes to MjData."""
import numpy as np

def ease(x):
    t=min(1.,max(0.,x))
    return t*t*t*(10+t*(-15.+6*t))

class Reach:
    defaults=dict(pitch=.115,yaw=.092,roll=.016,knee=.034,ankle=.002,force=.003)
    def __init__(self,m,d,feet,params=None):
        self.p={**self.defaults,**(params or {})}
        self.dt=m.opt.timestep*10
        self.feet=feet
        self.phase=None
        self.level=self.prior=self.age=self.press=0.
        self.roll=0.
    def act(self,d,u,phase,eta,mon,com):
        if self.phase!=phase:
            self.phase=phase;self.prior=self.level;self.age=0.
        if phase not in ('lift','door','clear','lever','release','lower','done'):
            return u
        p=self.p
        # Ramp after the docking gate, back off while clearing the door, and
        # use the actual contact policy phase switch for both withdrawal ramps.
        end,duration={'lift':(.47,1.20),'door':(.95,1.48),'clear':(.48,1.08),
                      'lever':(1.,1.23),'release':(.34,.93),'lower':(0.,1.08),'done':(0.,.4)}[phase]
        self.level=self.prior+(end-self.prior)*ease(self.age/duration)
        self.age+=self.dt
        z=self.level
        if not z:return u
        self.press+=.15*(min(8.,max(0.,float(mon.fd),float(mon.fl)))-self.press)
        # Limit shift if measured forward CoM is already near the toes.
        toe_margin=np.max(d.geom_xpos[self.feet,0])-com[0]
        safety=ease((toe_margin-.027)/.040)
        pitch=z*(p['pitch']*(.6+.4*safety)-p['force']*self.press)
        out=u.copy()
        out[12]+=p['yaw']*z
        out[13]+=p['roll']*z
        out[14]+=pitch
        # Right arm already follows world-frame IK. Let the free arm counterbalance.
        out[15]-=.72*pitch
        out[16]+=.047*z
        out[18]-=.085*z
        for j in (0,6):
            flex=z*p['knee']
            out[j]+=-.5*flex
            out[j+3]+=flex
            out[j+4]+=-.5*flex+z*p['ankle']
        return out
