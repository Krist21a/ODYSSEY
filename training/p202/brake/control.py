"""End-of-approach residuals in actuator radians. No direct state updates."""
import numpy as np

def ramp(x):
    x = min(1.,max(0.,x))
    return x*x*(3.-2.*x)

class Brake:
    defaults = dict(lead=-.10, ramp=.26, roll=0., knee=0., damping=0., center=0., hipv=-.20, halt=0.,
                    pitch=0., fade=.75, hip=.0)
    # Tune hipv in [-.30, -.05] rad s/m, lead in [-.20, -.04] s and ramp in [.18, .36] s.
    def __init__(self,m,d,feet,stand,params=None):
        self.feet=np.asarray(feet)
        self.stand=np.asarray(stand)
        self.p={**self.defaults,**(params or {})}
        self.prev=None
        self.vel=np.zeros(2)
        self.dt=m.opt.timestep*10.
        self.landed=False

    def act(self,d,base_target,eta,support,com):
        p=self.p
        out=base_target.copy()
        if eta>.8 or eta<-(p['fade']+.4):
            return out
        if self.prev is not None:
            self.vel+=.30*((com[:2]-self.prev)/self.dt-self.vel)
        self.prev=com[:2].copy()
        wt=ramp((p['lead']-eta)/p['ramp'])*(1.-ramp((-eta-p['fade'])/.4))
        if wt<=0:return out
        pos=d.geom_xpos[self.feet]
        centers=pos.mean(axis=1)
        if (all(support) or pos[:,:,2].min(axis=1).max()<.016) and abs(centers[0,0]-centers[1,0])<.15:
            self.landed=True
        roll=-np.clip(self.vel[1]*p['damping']+p['center']*(com[1]-centers[:,1].mean()),-.027,.027)
        for k,j in enumerate((0,6)):
            out[j+1]+=wt*p.get("hipv",0.)*self.vel[1]
            out[j+5]+=roll*wt*(1 if support[k] else .15)
            out[j+4]+=p['pitch']*wt*np.clip(self.vel[0],-.12,.12)*support[k]
            if self.landed:
                dk=wt*p['knee']*max(0.,out[j+3]-self.stand[j+3])
                out[j+3]-=dk
                out[j]+=.5*dk
                out[j+4]+=.5*dk
                out[j+1]+=wt*p['roll']*(self.stand[j+1]-out[j+1])
                out[j]+=wt*p['hip']*(self.stand[j]-out[j])
                out[j:j+6]+=wt*p.get("halt",0.)*(self.stand[j:j+6]-out[j:j+6])
        return out


