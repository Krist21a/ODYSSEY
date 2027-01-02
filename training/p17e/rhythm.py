"""Adaptive cadence, upright support, contralateral arms, damped stop for G1."""
from lab import params,move,np,math,Path
from reflex import Controller as Feedback,sat
STORE=Path(__file__).resolve().parent/'work_rhythm'
# Time per step, support knee, extra lift, step gain, feed speed, speed slope, turn factor,
# posture, lateral weight shift, phase lead, response to push, leg drive, ankle bias,
# shoulder swing, waist counterrotation, elbow, lateral/forward capture gains,
# ankle pitch velocity, position gains, lateral correction, heading response,
# brake hold, support bias
INIT=np.array([.352,.341,.221,1.025,1.04,.16,1.02, .040,-.030,.009, .100,.188,-.024,
               .615,-.053,.042, 1.,1.,.43, .68,.35,1.04, .0,.0])
SCALE=np.array([.012,.025,.019,.07,.048,.08,.053,.014,.008,.006,.030,.029,.007,
                .11,.035,.020,.23,.19,.060,.25,.28,.21, .14,.010])
def clamp(x,a,b):return min(b,max(a,x))
class First(Feedback):
    def __init__(self,p=None):
        if p is None:p=np.load(STORE/'best.npy') if (STORE/'best.npy').exists() else INIT
        self.cfg=p
        z=params('mixed').copy()
        z[[2,3]]*=p[16]
        z[[0,1]]*=p[17]
        z[16]*=p[21]
        super().__init__(z)
        k=self.gait.base.p
        k[1]=clamp(p[1],.25,.415)
        k[2]=clamp(p[2],.165,.285)
        k[3]=p[3]; k[4]=p[8];k[6]=p[11];k[9]=p[18];k[13]=p[9]
        k[17]=p[14]; k[21]=p[7];k[24]=p[12];k[5]+=p[23]
        self.rest=self.arm=self.stress=self.fast=self.elapsed=self.arm_v=0.
        self.moving=False
        self.braking=0.
        self.dx=self.dy=self.psi=None
    def act(self,e,v,w):
        dt=e.dt
        q=e.data.qpos;u=e.data.qvel;z=self.cfg
        a,b,c,d=q[3:7]
        xx=1-2*(c*c+d*d); yy=2*(b*c+a*d)
        vx=u[0]*xx+u[1]*yy;vy=u[1]*xx-u[0]*yy
        if self.psi is None:
            self.psi=math.atan2(yy,xx);self.dx=q[0];self.dy=q[1]
        x,y=self.dx-q[0],self.dy-q[1]
        ex=x*xx+y*yy;ey=y*xx-x*yy
        self.dx+=dt*v*math.cos(self.psi+w*dt*.5)
        self.dy+=dt*v*math.sin(self.psi+w*dt*.5)
        self.psi+=dt*w
        # Quicken the rhythm under a sudden velocity change or large inclination.
        speed=math.hypot(vx-self.cv,vy)
        stress=max(0.,(speed-.19)*5.,(math.hypot(b,c)-.033)*32.)
        self.stress=max(.90*self.stress,min(1.,stress))
        self.fast+=.090*(v-self.fast)
        T=z[0]-z[5]*(self.fast-.23)-z[10]*self.stress
        self.gait.base.p[0]=clamp(T,.219,.394)
        running=abs(v)+abs(w)>.001
        if running:
            self.braking=0.;self.moving=True
            vc=max(0.,v*z[4]+sat(z[19]*ex,.067)) if v>0 else v
            wc=z[6]*w+sat(z[20]*ey,.18)
        else:
            self.braking+=dt
            vc=wc=0.
        out=super().act(e,vc,wc)
        phase=self.gait.base.phase
        self.elapsed+=dt
        ready=clamp(self.elapsed/.5,0.,1.)
        ready=ready*ready*(3.-2.*ready)
        blend=max(.0,1.-self.braking/.23) if not running else 1.
        self.arm_v+=.13*(blend*min(.35,abs(vc)) - self.arm_v)
        self.arm_v=min(self.arm_v,.35)
        self.arm+=.22*(blend-self.arm)
        h=self.arm_v*clamp(z[13],.34,.91)
        shoulder=h*math.sin(phase-.16)
        elbow=clamp(z[15],.0,.092)*math.sin(phase-.45)*self.arm
        for i,s in ((15,1.),(22,-1.)):
            out[i]=-.047*ready+s*shoulder
            out[i+1]=s*(-.027*ready+.010*self.arm*math.cos(phase*2.))
            out[i+2]=-s*.025*ready
            out[i+3]=-.067*ready+s*elbow
        if self.moving and not running:
            # Do not let the small residual correction oscillate once stopped.
            fade=clamp(self.braking/.48,0.,1.)
            out[12]*=(1.-fade*.82)
            for j in (4,10):
                out[j]+=sat(-z[22]*self.fast,.036)
        return out

class Controller:
    """Select the frozen generation, or load an explicit development candidate."""
    def __new__(cls,p=None):
        if p is None:
            p=np.load(STORE/'best.npy') if (STORE/'best.npy').exists() else INIT
        if len(p)==24:
            return First(p)
        if len(p)==36:
            from rhythm_blend import Controller as Advanced
            return Advanced(p)
        raise ValueError("Rhythm requires 24 or 36 parameters")
