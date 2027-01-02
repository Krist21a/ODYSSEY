"""Causal, phase-dependent recovery residual. No modifications to human gesture time."""
from common110 import *
from observer110 import Observer
from flow import bound
from reflex import sat
# Clock, lateral and longitudinal gains, early swing capture, torso, stance ankle,
# differential support extension, late swing release, foot clearance, trim, taper.
INIT=np.array([.247,.70, .78,1., .20,.235, .22,.31, .08,.07, .14,.19,
               .38,.65, .11,.065, .95,.8, .10,.10, 1.,.06])
SCALE=np.array([.035,.24, .21,.18, .15,.19, .24,.26, .11,.12, .12,.17,
                .35,.38, .18,.14, .25,.26, .12,.14, .25,.10])
LO=np.array([.195,.18,.39,.43,-.19,-.21,-.70,-.8,-.20,-.23,-.13,-.22,
             -.43,-.37,-.45,-.25,.42,.15,-.3,-.27,.51,-.19])
HI=np.array([.345,.999,1.88,1.66,.67,.84,.87,1.3,.50,.55,.52,.74,
             1.51,1.69,.63,.35,1.47,1.7,.47,.65,1.75,.32])
class Controller(protect19.Controller):
    def __init__(self,p=None):
        super().__init__(release19.weights()[1])
        self.par=np.clip(INIT if p is None else p,LO,HI)
        self.z0=self.z.copy()
        self.tracker=Observer()
        self.adjust=np.zeros(15);self.offset=np.zeros(4)
        self.initial_clock=self.pace.base.p.copy()
        self.gains=self.nominal.copy()
        self.anchor=self.reaction.copy()
        self.H=0.
    def act(self,e,v=0.,w=0.,cue=0):
        o=self.tracker
        age=o.measure(e)
        if age<0 or age>106:
            if self.H:
                self.H=0.;self.z[:]=self.z0;self.nominal[:]=self.gains
                self.reaction[:]=self.anchor;self.adjust.fill(0.);self.offset.fill(0.)
            out=super().act(e,v,w,cue)
        else:
            out=self.redirect(e,v,w,cue,age)
        o.record(e,out)
        return out
    def redirect(self,e,v,w,cue,age):
        p=self.par;g=self.pace;clock=g.base
        q=e.data.qpos;u=e.data.qvel
        a,b,c,d=q[3:7]
        th=math.atan2(2*(a*d+b*c),1-2*(c*c+d*d))
        co,si=math.cos(th),math.sin(th)
        o=self.tracker
        # Integrated horizontal momentum discrepancy, in pelvis axes. The first
        # few samples estimate the remaining imbalance without a force schedule.
        jx=(o.jx*co+o.jy*si);jy=(o.jy*co-o.jx*si)
        early=bound(2.8-age*.4,1.,2.25)
        jx=sat(jx*early,.40);jy=sat(jy*early,.40)
        power=bound(math.hypot(jx,jy)/.157,0.,1.)
        t=DT*age
        fade=math.exp(-max(0.,t-.38*p[20])/(.29*p[20]))
        h=power*fade*bound((2.08-t)/.38,0.,1.)
        self.H=h
        if age<=2:self.offset.fill(0.)
        self.memory=max(self.memory,h)
        self.risk=max(self.risk,h*.88)
        self.z[6]=self.z0[6]+h*(p[2]-1.-self.z0[6])
        self.z[7]=self.z0[7]+h*(p[3]-1.-self.z0[7])
        self.z[9]=self.z0[9]+h*(p[0]-self.reaction[3]-self.z0[9])
        self.z[5]=self.z0[5]+h*(p[0]-self.z0[5])
        self.z[8]=self.z0[8]+h*p[18]
        self.z[11]=self.z0[11]+h*p[21]
        self.reaction[11]=self.anchor[11]+h*p[19]
        g.tau+=h*p[1]*min(p[0]-g.tau,0.)
        clock.period+=h*p[1]*min(p[0]-clock.period,0.)
        out=super().act(e,v,w,cue)
        cs=math.cos(self.phase);sn=math.sin(self.phase)
        # Horizontal capture offsets. Update only during unloading/swing, hold
        # until touchdown. Inward movement gets a separate (cross-step) limit.
        alpha=math.exp(-max(0.,t-.085)/.135)*h
        x=sat(jx*p[4]*alpha,.116);y=sat(jy*p[5]*alpha,.116)
        now=np.zeros(15)
        for j,(i,lr) in enumerate(((0,1.),(6,-1.))):
            up=max(0.,lr*cs)
            inward=jy*lr<0.
            rate=.05+.67*up
            ix=j*2
            self.offset[ix]+=rate*(x-self.offset[ix])
            self.offset[ix+1]+=rate*(y*(p[12] if inward else 1.)-self.offset[ix+1])
            ex,ey=self.offset[ix:ix+2]*(.74+.26*lr*sn)*bound((1.65-t)*3.,0.,1.)
            k=alpha*(lr*jy*p[13]+p[14]*up**2)+p[15]*up**2*h
            now[i]=-ex-.49*k
            now[i+1]=ey
            now[i+3]=k
            now[i+4]=ex-.51*k+sat((p[6]*alpha*jx+p[8]*h*(u[0]*co+u[1]*si-g.cv)),.125)
            now[i+5]=-ey-sat((p[7]*alpha*jy+p[9]*h*(u[1]*co-u[0]*si)),.13)
        now[14]=sat(p[10]*jx*alpha,.10)
        now[13]=-sat(p[11]*jy*alpha,.10)
        # Bounded servo lead on changing swing targets; return smoothly.
        diff=(now-self.adjust)
        self.adjust+=p[16]*diff
        delta=self.adjust.copy()
        for i in (0,6):delta[i:i+2]+=p[17]*diff[i:i+2]
        out[:15]+=delta
        self.actor.base.correct_observer(e,delta)
        return out
