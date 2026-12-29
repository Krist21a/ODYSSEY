"""Parametric alternating leg policy with filtered body-frame state feedback."""
import math
import numpy as np

# Rhythm, average bend, extra lift, stride gain, roll oscillation, ankle bias
# and speed/attitude feedback. The clock does not depend on world position.
DEFAULT=np.array([.255,.40,.225,.99,.003,-.001, .11,.34,.032,.13,
                  .21,.014,.065,.0,.0, .070,.026,.12, .99, 1.,.025,.0, .018,.0,.0,.0])
SIGMA=np.array([.018,.055,.055,.16,.024,.012, .084,.18,.018,.10,
                .15,.016,.052,.010,.018,.015,.012,.065, .4,.31,.031,.023,.013,.025,.009,.015])
class Controller:
    def __init__(self,params=None):
        self.p=DEFAULT if params is None else params
        self.phase=0.
        self.a=self.bend=self.v=self.w=self.ef=self.er=self.g=self.t=0.
        self.last=np.zeros(29)
        self.start=False
    def act(self,e,v=0.,w=0.):
        (T,K,H,L,Y,B,gs,gp,gd,gx,gr,gw,gl,kp,kr,h,k,A,yaw,twist,side,lean,xb,F,G,Z)=self.p
        T=max(.166,min(.40,T))
        dt=e.dt
        self.t+=dt
        a,b,c,d=e.data.qpos[3:7]
        ux,uy,uz,wx,wy,wz=e.data.qvel[:6]
        pitch=2*(a*c-d*b); roll=2*(a*b+c*d)
        cy=1-2*(c*c+d*d);sy=2*(b*c+a*d)
        self.ef+=.23*(ux*cy+uy*sy-self.ef)
        self.er+=.23*(uy*cy-ux*sy-self.er)
        self.g+=.14*(wz-self.g)
        self.v+=.084*(v-self.v);self.w+=.084*(w-self.w)
        self.a+=.115*(float(abs(v)+abs(w)>.001)-self.a)
        self.start|=abs(v)+abs(w)>.001
        if self.start:self.phase+=math.pi*dt/T
        c,s=math.cos(self.phase),math.sin(self.phase)
        r=min(1,self.t/.45)
        blend=r*r*(3.-2.*r)
        q=np.zeros(29)
        for i,lr in ((0,1.),(6,-1.)):
            up=max(0.,lr*c)
            knee=K*blend+H*self.a*up*up
            angle=lr*s*(T*.5/.615)*L*(self.v-lr*.119*twist*self.w)
            q[i]=-.49*knee-angle+gs*self.v+F*self.a
            q[i+1]=(Y*c+kp*s)*self.a+side*self.w
            q[i+2]=lr*s*self.w*T*.5*yaw
            q[i+3]=knee
            q[i+4]=-.51*knee+angle
            q[i+5]=-q[i+1]
        q[15]=self.v*s*.92; q[22]=-q[15]
        q[12]=A*self.a*s
        q[14]=lean*self.a
        u=q.copy()
        for i,lr in ((0,1.),(6,-1.)):
            for j,lag in ((0,h),(1,.064),(2,.010),(3,k),(4,.006)):
                u[i+j]+=lag*(q[i+j]-self.last[i+j])/dt
            u[i+4]+=max(-.095,min(.095,B*blend+gp*pitch+gd*wy+gx*(self.ef-self.v)-xb*self.v+G*self.a))
            u[i+5]+=max(-.06,min(.06,gr*roll+gw*wx+gl*self.er+Z*self.w))
            u[i+3]+=lr*kr*roll
        self.last=q
        return u
