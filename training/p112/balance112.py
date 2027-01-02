"""Phase-relative centroidal feedback for a free G1. No simulation search or scheduled pushes."""
from core112 import *
# Momentum gains XYZ, activation interval, broadening and elbow, support ankle pitch/roll,
# swing redirects, phase, response rate, regularizer, waist bias, asymmetry and brake.
INIT=np.array([.045,.055,.031,.94,.074,.065,.002,.002,.004,.004,.09,.24,.051,1.,.018,.78])
SCALE=np.array([.065,.066,.065,.21,.039,.06,.011,.012,.019,.019,.063,.075,.022,.38,.06,.27])
LOW=np.array([-.15,-.15,-.14,.56,.016,-.04,-.038,-.04,-.06,-.06,.04,.10,.024,.25,-.15,.27])
HIGH=np.array([.18,.18,.18,1.42,.154,.21,.038,.04,.06,.06,.24,.53,.13,1.75,.15,1.38])
@lru_cache(maxsize=1)
def reference_weights():
    with np.load(STORE/'free.npz') as z:return z['model']
class Balance(FixedArms):
    def __init__(self,p=None):
        super().__init__()
        self.par12=np.clip(INIT if p is None else p,LOW,HIGH)
        self.params[8:11]*=self.par12[13]
        self.ref12=reference_weights()
        self.speed12=0.;self.weights=np.array([.04,.024,.027,1.,1.,.24,.42,.0,.0,.0,1.,1.,.24,.42,.0,.0,.0])
        self.mem12=np.zeros(29)
        self.Href=np.zeros(3);self.err12=np.zeros(3)
        self.use_h=True;self.interventions=0
    def act(self,e,v=0.,w=0.,cue=0):
        phase=self.phase
        self.speed12+=.115*(v-self.speed12)
        out=super().act(e,v,w,cue)
        o=self.tracker
        # No change to normal walking, including free gait momentum.
        if 0<o.age<=89:
            p=self.par12
            q=e.data.qpos;u=e.data.qvel
            h,A=centroid(q,u,True)
            self.Href=features(phase,v,w,self.speed12)@self.ref12
            co,si=hz(q)
            own=np.array([co*h[0]+si*h[1],co*h[1]-si*h[0],h[2]])
            d=own-self.Href
            self.err12=d
            t=o.age*DT
            gain=min(1.,math.hypot(o.jx,o.jy)/.173)*min(1.,t/p[10])
            gain*=math.exp(-max(0.,t-.19)/(.26*p[3]))*min(1.,max(0.,(1.57-t)/.27))
            if v==0.:gain*=p[15]
            # Weighted damped inverse of the centroidal momentum matrix (waist and arms).
            # Encourage the free arm to take more of the reaction. The planted ankle
            # can change the external ground moment; internal torques alone cannot.
            amt=np.tanh(d/np.array([1.2,1.2,.46]))
            if not self.use_h:amt[:]=0.
            task=p[:3]*amt
            task[:2]=[co*task[0]-si*task[1],si*task[0]+co*task[1]]
            J=A[:,18:]
            W=self.weights.copy()
            if cue in (1,3):W[10:]*=.31
            if cue in (2,4):W[3:10]*=.31
            G=J.T*W[:,None]
            proj=G@np.linalg.solve(J@G+np.eye(3)*p[12],task)
            db=np.zeros(29)
            db[12:]=np.clip(proj,-.120,.120)
            db[12:15]=np.clip(db[12:15],-.043,.043)
            a=math.cos(self.phase)
            y=(o.jy*co-o.jx*si)/.26
            for k,arm,sgn in ((0,15,1.),(6,22,-1.)):
                unloaded=max(0.,a*sgn);support=1.-unloaded
                db[arm+1]+=sgn*p[4]+p[14]*y
                db[arm+3]-=p[5]
                db[k+4]+=p[6]*support*amt[1]
                db[k+5]+=p[7]*support*amt[0]
                long=p[8]*amt[1]*unloaded
                lat=p[9]*amt[0]*unloaded
                db[k]-=long;db[k+4]+=long
                db[k+1]-=lat;db[k+5]+=lat
            self.mem12+=p[11]*(gain*db-self.mem12)
            self.interventions+=1
        elif np.max(np.abs(self.mem12))>1.e-7:self.mem12*=.70
        else:return out
        out+=self.mem12
        self.actor.base.correct_observer(e,self.mem12[:15])
        self.tracker.record(e,out)
        return out
Controller=Balance
