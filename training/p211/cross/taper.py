"""Post-hoc transfer experiment. Unload the palm towards the end of the stroke, not after collision."""
from finalprep import *
from guard211 import Guarded,run211,servo
import types
class Taper(Guarded):
    def physics(self,u):
        if hasattr(self,'n0') and self.nomdepth>0.:
            k=len(self.response)-self.n0
            if k==230:
                load=np.mean([x[1] for x in self.response[-80:]])
                self.reduce=self.margin*(1.-.60*servo.slow((load-1.3)/.8))
                self.mon.events.append(dict(kind='taper',t=self.d.time,load=load,margin=self.reduce))
            if k>=230:
                h=servo.slow((k-230)/125)*(1.-servo.slow((k-420)/140))
                u=u.copy();u[22:]-=self.unload*self.reduce*h
                u=np.clip(u,*self.m.actuator_ctrlrange.T)
        super().physics(u)
def taper(c,src,ref,dest=None,margin=.004):
    class Actor(Taper):pass
    Actor.margin=margin
    f=types.FunctionType(run211.__code__,dict(run211.__globals__,Compliant=Actor),'run_taper',run211.__defaults__)
    return f(c,src,ref=ref,dest=dest)
def pilot(pair):
    c,dx=pair;i=c['seed']
    r=taper(c,FINAL5/f'{i}.npz',np.load(FINAL5/f'{i}.npy'),margin=dx)
    return dict(seed=i,condition=c['condition'],mm=dx*1000,success=r['success'],peak=r['peak'],impulse=r['impulse'],fall=r['fall'])
if __name__=='__main__':
    cases=[c for c in combined_cases() if c['seed'] in (2521604,2521606,2521607) and c['condition'] in ('normal','friction','ood','damping')]
    with ProcessPoolExecutor(5) as ex:
        results=list(ex.map(pilot,[(c,d) for d in (.003,.005) for c in cases]))
        a5.put(X5/'taper_pilot.json',results)
        for r in results:print(r['seed'],r['condition'],r['mm'],r['success'],round(r['peak'],3))
