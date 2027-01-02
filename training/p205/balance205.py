"""Support-aware lateral correction after landing. No access to future states or apparatus."""
import control205 as c5
from evaluate205 import *
class Support(c5.Landing):
    def finish(self,d,u,eta,support,com,p):
        ac=super().finish(d,u,eta,support,com,p)
        if eta>-.60:return ac
        l,r=d.geom_xpos[self.feet,1].mean(axis=1)
        mid=.5*(l+r)
        k,zone=self.tune
        dcm=com[1]+.20*d.qvel[1]-mid
        limit=min(zone,.33*abs(l-r))
        dy=dcm-np.clip(dcm,-limit,limit)
        offset=np.clip(k*dy,-.075,.075)
        self.bias=getattr(self,'bias',0.)*.87+.13*offset
        blend=slow((-eta-.60)/.62)
        for j in (1,7):
            ac[j]+=blend*self.bias;ac[j+4]-=blend*self.bias
        return ac
def balanced(case,tune=(1.35,.034),**kw):
    class S(Support):pass
    S.tune=tune
    old=c5.Landing;c5.Landing=S
    try:return c5.run205(case,locked(),variant='capture',**kw)
    finally:c5.Landing=old
def dev5(job):
    i,tune=job
    c=scenario(i,'regular')
    r=balanced(c,tune)
    return dict(tune=tune,**r)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        rows=[]
        for r in ex.map(dev5,[(i,t) for t in [(1.35,.034),(.75,.022),(2.1,.033)] for i in [2155107,2155122,2155127,2155135]]):
            rows.append(r);put(R5/'feedback_dev.json',rows)
            print(r['seed'],r['tune'],r['success'],r['fall'],r['stable'],r['power'],round(r['lever_peak_N'],2),round(r['duration'],2),flush=True)
