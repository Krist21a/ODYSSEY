from pathlib import Path
import sys,copy,json,os
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent/'p203')]
from release203 import *
import locomotion203 as L
from p20.arm import servo
from locomotion203 import load_world,mj,fall,feet_down,tilt
R=Path(os.environ.get('ODY_210_RUN',here/'run'))
def config(c):
    m,d,mon,feet,x,y=load_world(c)
    if not c['locked']:
        m.dof_damping[-1]=c['damping']*.020
        m.dof_frictionloss[-1]=c['friction']*.006
        mj.mj_forward(m,d)
    return m,d,mon,feet,x,y

class Slow(L.ContinuousEarly):
    # p20/probe.py formulation applied after P203 lift transition.
    def trajectory(self):
        t=self.age;phase=self.phase
        goal=super().trajectory()
        if phase==self.phase=='lever':
            ramp=servo.slow((t-.25)/.18)*servo.slow((.86-t)/.18)
            passed=servo.slow((self.monitor.lever-.022)/.065)
            self.age=t+(self.age-t)*(1.-.71*ramp*(1.-passed))
        return goal

def legacy(c,method='P203',dest=None):
    raw=L.ContinuousEarly;old=L.load_world
    L.load_world=config
    if method=='slow':L.ContinuousEarly=Slow
    try:return L.run203(c,policy(),dest=dest)
    finally:L.load_world=old;L.ContinuousEarly=raw

def template(seed):return R/'template'/f'{seed}.npz'
def nominal(seed):
    return dict(case_list()[-1],seed=seed,group='fixed_corridor',friction=1.,damping=1.,resistance=1.)
def generate(seed):
    p=template(seed)
    c=nominal(seed)
    if not p.exists():
        r=legacy(c,dest=p)
    else:r=json.loads(str(np.load(p)['result']))
    return seed,r['success'],r['lever_peak_N'],r['lever_contact'],r['duration']
if __name__=='__main__':
    seeds=[2510100+i for i in range(10)]+[2510200+i for i in range(4)]+[2510300+i for i in range(20)]
    (R/'template').mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        for info in ex.map(generate,seeds):
            print(*info,flush=True)
            with open(R/'templates.log','a') as f: print(*info,file=f)
