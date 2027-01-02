from pathlib import Path
import sys,time
DIR115=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR115.parent/'p113'))
from freeze113 import verify,policy,ground,rollout,Factory,CommandSource,summarize,np,motion,encode,fingerprint,T13,digest,load
from weight13.transfer import Controller as Base
from human.gait_reference import cycle_fit,PHASE
from human.g1_compare import measured_cycles
from concurrent.futures import ProcessPoolExecutor
def speed(job):
    v,mode,seed=job
    s=motion(seed,[(240,v,0.)],mu=.57,start=25,stop=100)
    with ground(s) as g:
        c=Base() if mode else policy('p113',g.model,g.data)
        r=rollout(s,Factory(CommandSource(c,s)))
        m=summarize(r)
        v1=float(np.mean(r.t[70:215,5]))
        try:w,t=measured_cycles(g.model,r.q,50.,(np.arange(r.n+1)>=s['a']+33)&(r.cmd[:r.n+1,0]>.1))
        except ValueError:t={'step_rate_spm':0,'advance_per_step_m':0}
    return [v,mode,m['n'],m['precise'],*[round(vv,4) for vv in [v1,m['peak_deg'],m['slip_mm'],m['error_cm'],t['step_rate_spm'],t['advance_per_step_m']]]]
if __name__=='__main__':
    verify(); a=Base()
    print(a.p,a.pace.p,a.pace.base.p,a.pace.pf,flush=True)
    with ProcessPoolExecutor(3) as pool:
        for row in pool.map(speed,[(v,i,9115100) for v in (.22,.26,.3,.34,.38,.42,.46,.5,.54,.58,.62,.7) for i in (0,1)]):
            print(row,flush=True)
