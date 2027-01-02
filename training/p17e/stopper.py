"""Command-integrating outer-loop stop controller for a supplied G1 gait.
The nominal path is advanced only by the current command. Body state is read-only.
"""
import math
from pathlib import Path
from functools import lru_cache
import numpy as np
from lab import params
from mixed import Controller as Mixed

HOME=Path(__file__).resolve().parent/'work_stop'
def clip(x,b):return min(b,max(-b,x))
def pos(x):return max(x,0.)
@lru_cache(maxsize=1)
def selected():
    return np.load(HOME/'best.npy') if (HOME/'best.npy').is_file() else START
# Selected gains correspond to position, damped forward capture, ankle and hip
# redistribution, lateral correction and optional short corrective steps.
START=np.array([.35,.17, .10,.0,.05, .35,.8, .25,.05,.01, .20,.07,.08,.01, .035,.15,.27,.25, .020,.18,.15, .12])
SCALE=np.array([.28,.11, .13,.08,.07,.65,.6, .21,.14,.03,.15,.09,.08,.03, .025,.14,.18,.15,.022,.09,.18,.11])

class Controller:
    def __init__(self,p=None,base=None):
        self.base=Mixed(params('mixed')) if base is None else base
        self.p=selected() if p is None else p
        self.theta=None
        self.moved=False
        self.until=0.
        self.active=0.
        self.idle=0.
        self.fx=self.fy=self.lx=self.ly=0.
        self.v0=self.vr=0.
    def act(self,e,v=0.,w=0.):
        q=e.data.qpos;u=e.data.qvel;dt=e.dt
        a,b,c,d=q[3:7]
        if self.theta is None:
            self.theta=math.atan2(2*(a*d+b*c),1-2*(c*c+d*d))
            self.rx,self.ry=q[0],q[1]
        if abs(v)+abs(w)>.0001:
            self.theta+=.5*dt*w
            self.rx+=v*dt*math.cos(self.theta)
            self.ry+=v*dt*math.sin(self.theta)
            self.theta+=.5*dt*w
            self.v0=v
            self.moved=True
            self.idle=self.active=self.until=0.
            return self.base.act(e,v,w)
        if not self.moved:return self.base.act(e,v,w)
        (vx,vy,ax,lead,k,hip,sway,yx,yy,yr,tx,ty,stiff,roll,gate,vel,step,fade,
         settle,hold,turn,open_)=self.p
        # Position and velocity errors expressed in the current pelvis frame.
        yaw=math.atan2(2*(a*d+b*c),1-2*(c*c+d*d));co,si=math.cos(yaw),math.sin(yaw)
        dx=q[0]-self.rx;dy=q[1]-self.ry
        ex=clip(dx*co+dy*si,.145);ey=clip(dy*co-dx*si,.145)
        ux=clip(u[0]*co+u[1]*si,.65);uy=clip(u[1]*co-u[0]*si,.65)
        pitch=2*(a*c-b*d);side=-2*(a*b+c*d)
        self.idle+=dt
        # Hysteretic recovery stepping. Smooth commands decay to stationary stance.
        disturbance=pitch+max(0,vel)*ux+max(0,lead)*u[4]-.12*self.v0*math.exp(-self.idle/.15)
        if self.idle<.71 and disturbance>max(.025,gate):
            self.until=max(self.until,min(.77,self.idle+max(.045,min(.32,hold))))
        if self.idle<self.until:
            cmd=clip(step*(ux+2*pitch)-fade*ex,.19)
            rot=clip(turn*math.sin(self.theta-yaw),.17)
            cmd=max(.002,cmd)
            self.active+=dt
        else:cmd=rot=0.
        o=self.base.act(e,cmd,rot)
        x=clip(vx*ex+ax*ux+yx*pitch+yr*u[4],.079)
        y=clip(vy*ey+k*uy+yy*side-roll*u[3],.060)
        self.fx+=.32*(x-self.fx)
        self.fy+=.32*(y-self.fy)
        self.lx+=.17*(clip(tx*ex+stiff*ux,.086)-self.lx)
        self.ly+=.17*(clip(ty*ey+settle*uy,.052)-self.ly)
        for j in (0,6):
            o[j]+=hip*self.fx-self.lx
            o[j+1]+=sway*self.fy+self.ly
            o[j+4]+=self.fx+self.lx
            o[j+5]+=-self.fy-self.ly
        o[14]+=open_*self.fx
        return o
