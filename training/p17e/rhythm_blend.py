"""Second-stage dynamic yaw and foot placement correction for a circular reference."""
from rhythm import First,STORE,clamp,sat,np,math
EXTRA=np.array([1.24,.84,-1.25,.65,.15,.0,.0,.0,.0,.0,.0,.0])
SPREAD=np.array([.17,.13,.38,.55,.19,.042,.035,.10,.08,.19,.10,.04])
class Controller(First):
    def __init__(self,p=None):
        if p is None:p=np.load(STORE/'v2'/'best.npy')
        super().__init__(p[:24])
        self.extra=p[24:]
        self.gait.p=self.gait.p.copy()
        self.gait.p[:2]*=p[24]
        self.gait.p[2:4]*=p[25]
        self.gait.base.phase=p[26]
        self.original=self.gait.p.copy()
        self.lat=0.
    def act(self,e,v,w):
        side,rot,start,kpath,ahead,fast,slow,lean,rot_fast,drive_extra,ws,drift=self.extra
        q=e.data.qpos;dt=e.dt
        a,b,c,d=q[3:7];cy=1-2*(c*c+d*d);sy=2*(b*c+a*d)
        if self.psi is not None and (abs(v)+abs(w)>.001):
            self.lat+=.22*((self.dy-q[1])*cy-(self.dx-q[0])*sy-self.lat)
            self.goal=self.psi+sat(kpath*self.lat,.30)+ahead*w
        ratio=clamp((self.fast-.22)/.16,0.,1.)
        self.gait.base.p[6]=self.cfg[11]+fast*ratio+slow*(1.-ratio)
        self.gait.base.p[3]=self.cfg[3]+drive_extra*ratio
        self.gait.base.p[21]=self.cfg[7]+lean*ratio
        self.gait.p[2:4]=self.original[2:4]*(1.+rot_fast*ratio)
        self.gait.p[0]=self.original[0]+ws*ratio
        self.gait.p[5]=self.original[5]+drift
        return super().act(e,v,w)
