"""High-clearance, terrain-blind locomotion mode. Receives the same proprioception as reflex."""
import math,numpy as np
from lab import params
from reflex import Controller as Feedback,sat
DEFAULT=np.array([.216,.475,.40,.955,.195,.015, .025,.025,.015, .034,.0,.010, .9,.96,.0,.0, .0,.0])
SIGMA=np.array([.016,.044,.065,.084,.042,.008,.035,.030,.022,.035,.024,.009,.26,.18,.021,.018,.029,.036])

class Controller(Feedback):
    def __init__(self,p=None):
        self.t=DEFAULT if p is None else p
        base=params('joint').copy()
        T,K,H,L,drive,bias,tx,ty,dl,toe,ang,lag,kturn,carry,roll,rock,ank,brake=self.t
        base[11]=max(.043,.063+dl)
        base[16]*=kturn;base[17]*=carry
        base[0]+=tx;base[2]+=ty
        super().__init__(base)
        g=self.gait.base.p
        g[0]=T;g[1]=K;g[2]=H;g[3]=L;g[6]=drive;g[5]+=bias
        g[4]+=roll;g[13]+=rock;g[15]+=lag;g[7]+=ank;g[9]+=brake
    def act(self,e,v=0.,w=0.):
        o=super().act(e,v,w)
        c=math.cos(self.gait.base.phase);s=math.sin(self.gait.base.phase)
        for i,side in [(0,1.),(6,-1.)]:
            k=max(0.,c*side)*self.gait.base.a
            o[i+4]-=self.t[9]*k
            o[i]+=self.t[10]*k
        return o
