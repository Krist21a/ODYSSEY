"""Sensor-triggered split step. Parameters are trainable, not indexed by push direction or seed."""
import math
import numpy as np

# half-width of sagittal split (radians/rate), step time, clearance,
# support bend, fore-aft bias, swing pitch, tracking lead for hip/knee/ankle,
# feedback around the settled stance and while swinging, lateral response.
DEFAULT = np.array([.66, .256,.77,.19, .0, .015, .057,.021,.007,
                    .57,.079,.24,.050,-.025,-.025,.00,.0,.0,.13,.04, .95, .08,
                    -.50, .04, .35, .17, .015, -.045])
SIGMA   = np.array([.13,.036,.11,.08,.038,.05,.018,.012,.010,
                    .37,.046,.28,.040,.044,.034,.045,.023,.03,.12,.025,.20,.05,
                    .26, .06,.2,.10,.045,.04])

def sat(x,b): return max(-b,min(b,x))
def ss(t): return t*t*(3-2*t)

class Controller:
    def __init__(self,params=None):
        self.p = DEFAULT if params is None else params
        self.k=-1
        self.i=0
        self.drive=0
        self.y=0
        self.triggered=False
    def act(self,e,v=0.,w=0.):
        o=np.zeros(29)
        d=e.data
        q=d.qpos
        a,b,c,g=q[3:7]
        pitch=2*(a*c-g*b)
        roll=2*(a*b+g*c)
        vx,vy=d.qvel[:2]
        self.i+=1
        if self.k<0:
            if self.i < 9 or not (vx < -.085 or vx > .265):
                return o
            self.triggered=True
            self.k=0
            self.s=1 if vy>0 else -1
            self.dir=1 if vx>0 else -1
        (scale,T,H,K,B,P,h,k,an,ap,av,rp,rv,F,G,X,Y,Z,lh,lv,st,wa,slow,slow2,arm,yaw,flex,shift)=self.p
        T=max(.174,min(.42,T))
        if self.k<=4:
            speed = self.dir * vx
            self.drive=min(.53,max(self.drive,speed,.136))
            self.y=max(self.y,self.s*vy)
        div=1 if self.dir<0 else st
        split=min(.39,max(.09,scale*self.drive*div))
        s=self.s
        t=min(1., self.k*.02/T)
        self.k+=1
        r=ss(t)
        sine=math.sin(math.pi*t)
        bell=sine*sine
        dr=6*t*(1-t)/T
        db=math.pi*math.sin(2*math.pi*t)/T
        sag=-self.dir*split
        pitch_c=sat(ap*pitch+av*d.qvel[4],.11)
        roll_c=sat(rp*roll+rv*d.qvel[3],.064)
        for side,idx in [(1,0),(-1,6)]:
            sw=side==s
            bend=K*r + (H*bell if sw else flex*bell)
            dknee=K*dr + (H*db if sw else 0)
            x=sag*(1 if sw else -(1+slow))+B+shift
            peak=(F if sw else G)
            thigh=x*r+peak*bell
            dthigh=x*dr+peak*db
            o[idx] = thigh-.50*bend + h*(dthigh-.5*dknee)
            o[idx+3] = bend+k*dknee
            o[idx+4] = -thigh-.50*bend-an*(dthigh+.5*dknee)+(P*bell if sw else 0)+pitch_c
            o[idx+2] = -s*yaw*bell
            o[15 if sw==(s==1) else 22] = arm*bell*(1 if sw else -1)
            o[idx+1] = s*((X if sw else Y)*bell + (Z + lh*self.y)*r*(1 if sw else -.5)+slow2*r)
            o[idx+5] = -o[idx+1]+roll_c+s*lv*bell
        o[14]=wa*bell
        return o
