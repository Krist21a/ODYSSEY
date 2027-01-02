"""Pre-landing lateral support transfer. Only consumes current proprioceptive and foot state."""
from pathlib import Path
import sys
import numpy as np

TRAIN=Path(__file__).resolve().parents[2]
if str(TRAIN/'p205') not in sys.path:sys.path.insert(0,str(TRAIN/'p205'))
from balance205 import Support,slow


class Early(Support):
    tune=(1.35,.034)
    mode='phase'
    gain=.74
    horizon=.19
    zone=.021
    timing=.16
    speedterm=.064
    ankle=1.
    press=0.
    gate_delay=.06
    width_gain=.32
    width_goal=.162
    capture=.075

    def finish(self,d,u,eta,support,com,p):
        ac=super().finish(d,u,eta,support,com,p)
        if self.mode=='original' or eta>1.32 or eta< -1.24:return ac
        y=d.geom_xpos[self.feet,1].mean(axis=1)
        mid=.5*(y[0]+y[1])
        width=abs(y[0]-y[1])
        vy=float(d.qvel[1])
        if self.mode=='beat':
            # Shift P205's low-pass onset forward by one typical half-stride.
            if eta>-.14:return ac
            dy=com[1]+.20*vy-mid
            limit=min(self.tune[1],.33*width)
            raw=np.clip(self.tune[0]*(dy-np.clip(dy,-limit,limit)),-.075,.075)
            self.beat=getattr(self,'beat',0.)*.87+.13*raw
            offset=(slow((-eta-.14)/.62)-slow((-eta-.60)/.62))*self.beat
        elif self.mode=='place':
            # Replan the width at each of the last three swing phases. The stance
            # ankle is untouched and each swing correction fades after contact.
            if not hasattr(self,'landing'):self.landing=np.zeros(2)
            delta=com[1]-mid+self.horizon*vy
            window=slow((1.22-eta)/.39)*slow((eta+.18)/.24)
            for leg,sg in enumerate((1.,-1.)):
                target=0.
                if not support[leg] and support[1-leg]:
                    predicted=sg*(self.width_goal-width)*self.width_gain+self.capture*delta
                    target=np.clip(predicted/.6378,-.022,.022)*window
                speed=.19 if target else .25
                self.landing[leg]+=speed*(target-self.landing[leg])
                j=leg*6+1
                ac[j]+=self.landing[leg];ac[j+4]-=self.landing[leg]
            return ac
        elif self.mode=='phase':
            # Track the support transition and estimate lateral capture-point overshoot.
            if bool(support[0])!=bool(support[1]):
                self.incoming=1. if support[1] else -1.
            incoming=getattr(self,'incoming',0.)
            if eta>-.04 and incoming:self.end_side=incoming
            delta=com[1]-mid+self.horizon*vy
            limit=min(self.zone,.18*width)
            dy=delta-np.clip(delta,-limit,limit)
            # Fade out the old support-side correction before the terminal transfer.
            gate=slow((self.timing-eta)/.18)*(1.-slow((-eta-.30)/.48))
            share=.5 if not all(support) else 1.
            alignment=np.clip(12*incoming*vy,0.,1.)
            raw=gate*share*(self.gain*dy*(.3+.7*alignment)+self.speedterm*vy)
            self.transfer=getattr(self,'transfer',0.)*.72+.28*np.clip(raw,-.027,.027)
            offset=self.transfer
            # Bias the trailing leg toward extension during the final load transfer.
            # Keep ankle pitch and the nominal sagittal line of the leg unchanged.
            side=getattr(self,'end_side',0.)
            if self.press and side:
                j=6 if side>0 else 0
                load=slow((self.gate_delay-eta)/.18)*(1.-slow((-eta-.24)/.28))
                risk=np.clip((side*delta+.020)/.055,0.,1.)
                flex=self.press*load*(.55+.45*risk)
                ac[j]+=.49*flex;ac[j+3]-=flex;ac[j+4]+=.51*flex
        else:raise ValueError(self.mode)
        for j in (1,7):
            ac[j]+=offset;ac[j+4]-=self.ankle*offset
        return ac
