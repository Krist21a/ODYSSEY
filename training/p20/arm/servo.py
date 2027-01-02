"""FIRST LIGHT: free standing, 50 Hz hand-edge impedance policy. No object or root writes."""
import math
import numpy as np
from .kinematic import Reach

RANGE=np.array([.015,.008,.014,.010,.015,.20])
def clamp(x):return min(1.,max(0.,x))
def slow(t):
    t=clamp(t);return t*t*t*(10+t*(-15.+6*t))
def spline(waypoints,t):
    a=np.array(waypoints)
    # C1 piecewise cubic. Zero entry and exit speed for each contact decision.
    n=len(a)-1;u=min(n-1.e-9,max(0.,t*n))
    j=int(u);u-=j
    m0=.5*(a[j+1]-a[j-1]) if j else 0.
    m1=.5*(a[j+2]-a[j]) if j+1<n else 0.
    return a[j]+u*(1.-u)**2*m0+(3.-2.*u)*u*u*(a[j+1]-a[j])+u*u*(u-1.)*m1
class Arm:
    """x, y are the cabinet's calibrated world anchor; Ctrl absolute targets in/out."""
    def __init__(self,m,d,monitor,x,y,params=None):
        self.m,self.d,self.monitor=m,d,monitor
        self.x,self.y=x,y
        self.params=np.zeros(6) if params is None else np.asarray(params,dtype=float)
        if self.params.shape!=(6,):raise ValueError('Need six residual parameters')
        self.kin=Reach(m);self.q=d.qpos[29:36].copy()
        self.phase='lift';self.age=0.;self.elapsed=0.;self.done=False
        self.wrench=0.;self.press=0.;self.goal=np.zeros(4)
        self.start=np.array([*self.kin.hand(d)[0],-1.452])
        self.origin=np.array([x,y,0.,0.])
        self.pose=self.start-self.origin
        self.arm0=self.q.copy()
        self.damp=-m.actuator_biasprm[22:29,2]/m.actuator_gainprm[22:29,0]
        self.kp=m.actuator_gainprm[22:29,0]
        self.des=self.q.copy()
        self.times={self.phase:float(d.time)}
        self.abort=False
    def move(self,phase):
        self.pose=self.goal.copy()
        self.phase=phase;self.age=0.
        self.times[phase]=float(self.d.time)
    def trajectory(self):
        t=self.age;mon=self.monitor;g=self.phase
        dx,dz,lx,lz,dy,beta=np.clip(self.params,-RANGE,RANGE)
        lift_start=self.start-self.origin
        if g=='lift':
            self.goal=spline([lift_start,[-.172,-.147,.672,-.89],[-.103,-.14,.869,.015],[-.060,dy-.053,1.006+dz,.475],[-.039,dy-.03,1.06+dz,.596]],t/1.82)
            if t>=1.82:self.move('door')
        elif g=='door':
            self.goal=spline([self.pose,[.009,dy-.03,1.062+dz,.49],[.078+dx*.5,dy-.03,1.071+dz,.365],[.118+dx,dy-.03,1.094+dz,.325]],t/1.48)
            if t>=1.58 or mon.door>1.12 or mon.fd>17.:self.move('clear')
        elif g=='clear':
            self.goal=spline([self.pose,[.032,dy-.03,1.06+dz,.45],[-.022,dy-.025,.992,.33],[.024,dy,.951+lz,.15]],t/1.22)
            if t>=1.22:self.move('lever' if mon.opened and not self.abort else 'lower')
        elif g=='lever':
            self.goal=spline([self.pose,[.083,dy,.951+lz,.11],[.120+lx*.4,dy,.946+lz,.08],[.157+lx,dy,.939+lz,.045]],t/1.46)
            if t>=1.76 or mon.power or mon.lever>=.455 or mon.fl>5. or self.abort:
                # Do not push against the hard lever stop while the monitor verifies the detent.
                self.goal[0]=min(self.goal[0],self.kin.hand(self.d)[0][0]-self.x-.0015)
                self.move('release')
        elif g=='release':
            self.goal=spline([self.pose,[.081,dy,.947+lz,.1],[.018,dy,.946,.19]],t/.88)
            if t>=.88:self.move('lower')
        elif g=='lower':
            self.goal=spline([self.pose,[-.076,-.089,.896,.19],[-.116,-.152,.773,-.42],[-.182,-.154,.654,-1.02],lift_start],t/1.76)
            if t>=1.76:self.move('done');self.done=True
        self.elapsed+=.02
        force=mon.fl if self.phase=='lever' else mon.fd
        self.wrench+=.35*(force-self.wrench)
        self.age+=.02*(1.+beta if self.phase in ('door','lever') else 1.)*max(.33,1.-.13*max(0.,self.wrench-2.))
        return self.origin+self.goal
    def act(self,u):
        if self.done:return u.copy()
        q=self.d.qpos
        point=self.trajectory()
        goal=self.kin.solve(q,self.q,point[:3],point[3],3)
        # Limit target speed and blend the entry and exit to/from the normal gait.
        step=np.clip(goal-self.q,-.056,.056)
        self.q+=step
        blend=slow(self.elapsed/.38)
        if self.phase=='lower':blend*=1.-slow((self.age-.93)/.83)
        if self.done:blend=0.
        ref=self.q+self.damp*step/.020*.55+self.d.qfrc_bias[28:35]/self.kp*.8
        self.des=ref
        a=u.copy()
        a[22:29]=(1.-blend)*u[22:29]+blend*ref
        # Let the left shoulder retreat at long reach, without making a second contact.
        a[15]+=.105*blend*clamp((point[0]-q[0]-.1)/.28)
        a[18]-=.178*blend
        return np.clip(a,*self.m.actuator_ctrlrange.T)
