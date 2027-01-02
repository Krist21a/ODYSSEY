"""Final weight acceptance. Reduce late leg cycling when the final swing lands."""
from fusion import *
import fusion
Original=advance.Controller
class Settle(Original):
    def __init__(self,g):
        super().__init__(g);self.stilling=-1;self.braking=0.;self.hold=None
    def act(self,e,v,w,cue):
        u=super().act(e,v,w,cue)
        if v>.10:self.stilling=0
        if v or self.stilling<0:return u
        self.stilling+=1
        q=e.data.qpos;vel=e.data.qvel
        if self.hold is None and self.stilling>1:
            pos=self.ground.points
            feet=pos[:,:,2].min(axis=1)
            span=pos[:,:,0].mean(axis=1)
            if feet.max()<.018 and np.ptp(span)<.14 and abs(vel[0])<.205 and tilt(q)<.15:
                self.hold=self.stilling
        if self.hold is not None:
            t=(self.stilling-self.hold)*DT
            weight=self.k*slow((t+.025)/.225)*(1.-slow((t-.42)/.56))
            if self.stilling<65:
                # End the swing, retaining ankle feedback and steering against lateral roll.
                for j in (0,6):
                    u[j]*=1.-.68*weight;u[j+3]*=1.-.87*weight;u[j+4]*=1.-.44*weight
                    u[j+1]*=1.-.80*weight;u[j+5]*=1.-.55*weight
        return u
def go(case,g,k,variant='full',**kw):
    class Policy(Settle):pass
    Policy.k=k
    old=fusion.advance
    try:
        fusion.advance=SimpleNamespace(final=advance.final,Controller=Policy)
        return episode(case,g,variant=variant,**kw)
    finally:fusion.advance=old
def probe(args):
    k,i=args
    c=read(RUN/'cases.json')['train'][i]
    r=go(c,INIT,k,dry=True)
    return [i,k,r['arrival'],r['short'],r['count'],round(r['position_error'],3),round(r['lat_acc'],3),round(r['jerk'],1)]
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        for a in pool.map(probe,[(k,i) for i in range(6) for k in (0.,.66,.96)]):print(a,flush=True)
