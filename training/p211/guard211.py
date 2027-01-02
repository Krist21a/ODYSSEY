"""Independent P211 follow-up. The 500 Hz load estimate uses simulated contact force.
No machine state, angle, outcome, timestamp of detent crossing or condition label is read.
"""
from pathlib import Path
import sys,types
sys.path.insert(0,str(Path(__file__).resolve().parent))
from trial211 import *
class Guarded(Compliant):
    def control(self,action,reflex=True,depth=None):
        self.n0=len(self.response)
        self.nomdepth=DEPTH211[action] if depth is None else depth
        J=np.zeros((3,self.m.nv))
        mj.mj_jac(self.m,self.d,J,None,self.d.geom_xpos[self.m.geom('right_palm').id],self.wrist[1])
        A=J[:,28:35]
        self.unload=A.T@np.linalg.solve(A@A.T+.003*np.eye(3),np.array([1.,0.,0.]))
        self.trim=0.;self.loadestimate=None
        super().control(action,reflex,depth)
    def physics(self,u):
        if hasattr(self,'n0'):
            k=len(self.response)-self.n0
            if k==150 and self.nomdepth>.003:
                self.loadestimate=float(np.mean([x[1] for x in self.response[-100:]]))
                # Adapted from the three original overrun examples. Keep a 3mm margin
                # for low-load strokes, preserve the original plan under resistance.
                self.trim=max(0.,self.nomdepth-.003)*(1.-servo.slow((self.loadestimate-.65)/.25))
                self.mon.events.append(dict(kind='load_trim',t=self.d.time,mean_N=self.loadestimate,trim_mm=1000*self.trim))
            if self.trim:
                scale=servo.slow((k-150)/150.)*(1.-servo.slow((k-400)/135.))
                u=u.copy()
                u[22:]-=self.unload*self.trim*scale
                u=np.clip(u,*self.m.actuator_ctrlrange.T)
        super().physics(u)
# The frozen evaluator is reused with a private class binding. No shared globals are mutated.
_execute=types.FunctionType(run211.__code__,dict(run211.__globals__,Compliant=Guarded),'_execute',run211.__defaults__)
def run211guard(case,template_path,dest=None,ref=None,reflex=True,force_action=None,depth=None):
    r=_execute(case,template_path,dest,ref,reflex,force_action,depth)
    details=[x for x in r['events'] if x['kind']=='load_trim']
    r['trim_mm']=details[0]['trim_mm'] if details else 0.
    r['method']='P211_guard'
    if dest:
        with np.load(dest) as z:a=dict(z)
        a.update(result=json.dumps(r,default=serial),policy='P2.1.1 Guard')
        np.savez_compressed(dest,**a)
    return r
def check(seed):
    path=OUT211/'test'/f"{seed}_normal.json";c=read(path)['case'];p=tmpl(seed)
    r=run211guard(c,p,ref=np.load(OUT211/'data'/f'nominal_{seed}.npy'),dest=OUT211/'film'/f"guard_{seed}.npz")
    put(OUT211/'guard'/f'{seed}_diagnosis.json',r)
    return seed,r['success'],r['peak'],r['trim_mm']
if __name__=='__main__':
    (OUT211/'guard').mkdir(exist_ok=True)
    for seed in [2521301,2521310,2521312]:print(check(seed),flush=True)
