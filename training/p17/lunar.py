"""Specialized uniform 4 m/s^2 profile; gravity is not inferred from the simulation state."""
from lab import params,np
from reflex import Controller as Loop
DEFAULT=np.array([.221,.479,.226,.95,.195,-.008,.8,.025, .73,.32,.37,.33,.097,.073,1.48,.50,.24,1.18,1.04,.0, .0,.0,.02])
SIGMA=np.array([.018,.051,.046,.12,.044,.014,.21,.033,.23,.14,.18,.13,.030,.028,.45,.32,.14,.21,.10,.027,.084,.037,.032])
class Controller(Loop):
    def __init__(self,p=None):
        self.hyper=DEFAULT if p is None else p
        T,K,H,L,drive,bias,gy,roll,px,vx,py,vy,cap,lead,turn,sway,integral,rot,speed,ank,shift,pitch,foot=self.hyper
        base=params('joint').copy()
        base[0:4]=px,vx,py,vy
        base[8]=lead;base[11]=cap;base[16:19]=turn,sway,integral
        base[20]=pitch;base[21]=foot
        super().__init__(base)
        g=self.gait.base.p
        g[0:4]=T,K,H,L;g[6]=drive;g[5]+=bias;g[7]=gy;g[4]+=roll;g[11]+=ank
    def act(self,e,v=0.,w=0.):
        # Update the reference with the original command; calibrate the executed angular speed.
        self.goal+=w*(1.-self.hyper[17])*e.dt
        self.lag+=v*(1.-self.hyper[18])*e.dt
        o=super().act(e,v*self.hyper[18],w*self.hyper[17])
        o[14]+=self.hyper[20]*self.gait.base.a
        return o
