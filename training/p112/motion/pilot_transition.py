"""Local small development panel. Uses no official P1.11 or P1.12 seeds."""
import sys
from pathlib import Path
TRAIN=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(TRAIN/'p111'))
from core111 import *
from release111 import Controller
from evaluate19 import human_score,hand_stats
from transition import Transition,event,metrics,DEFAULT
def scenario(j):
    seed=8257000+j
    rng=np.random.default_rng(seed+450)
    w=rng.uniform(.145,.22)*(-1 if j%2 else 1)
    seq=[(89,.205,w),(93,.24,0.),(77,0.,0.),(121,.215,-w)] if j%3!=1 else [(142,.216,w),(125,.195,-w)]
    pulses=[] if j<8 else [[int(rng.integers(68,158)),float(rng.uniform(3.8,7.4)),float(rng.uniform(-170,170))]]
    s=motion(seed,seq,pulses,float(rng.uniform(.47,.78)),25,97)
    x=31
    order=rng.permutation(np.arange(1,8))
    for h in order:
        end=min(s['b']+27,x+int(rng.integers(38,77)))
        if end-x<15:break
        s.setdefault('cues',[]).append([x,end,int(h)])
        x=end
    return s

def simulate(job):
    j,label,p,notice=job;s=scenario(j)
    cues=schedule(s)
    class Ctrl(Controller):
        def __init__(self,_):
            super().__init__();self.actor=Transition(self.actor,p);self.j=0
        def act(self,e,v,w,cue):
            if notice:
                val=event(cues,self.j)
                if val:self.actor.announce(*val)
            self.j+=1
            return super().act(e,v,w,cue)
    r=rollout(s,Ctrl if label!='baseline' else Controller)
    row=dict(human_score(r),**hand_stats(r),**metrics(r),version=label,hash=fingerprint(r))
    return row
def develop(configs,jobs):
    names=list(configs)
    tasks=[(j,label,*configs[label]) for j in jobs for label in names]
    with ProcessPoolExecutor(2) as pool:rows=list(pool.map(simulate,tasks))
    keys=('blend_arm_jerk','blend_cmd_jerk','arm_jerk','switch_jerk','blend_trunk_jerk','blend_arm_rate','blend_peak_dps','pose_deg','wrist_cm','lag_ms','release_jerk','error_cm')
    mask=[i for i in range(len(jobs)) if all(v['alive'] for v in rows[i*len(names):(i+1)*len(names)])]
    print('Common',len(mask),'of',len(jobs),keys)
    for name in names:
        a=[r for r in rows if r['version']==name]
        print(name,[sum(v[k] for v in a) for k in ('alive','done','precise')], [round(float(np.median([a[i][k] for i in mask if a[i][k] is not None])),3) for k in keys],flush=True)
    return rows
if __name__=='__main__':
    configs={'baseline':(None,False),'short':((6,.00,1.74,2.,-.015),True),
             'carry':((6,.00,1.74,2.,-.015,.95),True),'mixed':((7,.012,1.67,1.5,-.003,.88),True)}
    values=develop(configs,[2,3,5,6,7,8,10,11])
