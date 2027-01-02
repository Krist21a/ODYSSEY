"""P1.13 motion development, no G1 device connection."""
import sys
from pathlib import Path
HOME13=Path(__file__).resolve().parent
TRAIN=HOME13.parents[1]
sys.path[:0]=[str(TRAIN/'p113'),str(TRAIN/'p112')]
from release112 import Controller,CommandSource,Factory,rollout,summarize,encode,np,motion,time,ProcessPoolExecutor,fingerprint
from cases112 import chain
from motion.transition import metrics,Transition
from evaluate19 import hand_stats
from actor18 import skills
def probe(job):
    import blend13.flow as flow
    j,name,param,notice=job
    s=chain(8660000+j,j)
    c=Controller()
    c.preview_ok=notice
    if name!='old':flow.install(c,param)
    r=rollout(s,Factory(CommandSource(c,s)))
    return dict(summarize(r),**metrics(r),**hand_stats(r),name=name,preview=notice,seed13=s['seed'],fingerprint=fingerprint(r))

def panel(settings,seeds,notice=True):
    tasks=[(i,k,v,notice) for i in seeds for k,v in settings.items()]
    t=time.perf_counter()
    with ProcessPoolExecutor(2) as pool:
        data=[]
        for i,r in enumerate(pool.map(probe,tasks)):
            data.append(r)
            if i%len(settings)==len(settings)-1:
                print('seed',r['seed13'],round(time.perf_counter()-t,2),'sec',flush=True)
    printout(data,settings.keys())
    return data

def printout(data,names):
    fields='blend_arm_jerk blend_trunk_jerk blend_wrist_cm blend_span_deg blend_gain blend_arm_rms_deg blend_peak_dps release_jerk lag_ms error_cm'.split()
    good={r['seed13'] for r in data}-{r['seed13'] for r in data if not r['alive']}
    print('common',len(good),'alive precise',*fields)
    for k in names:
        rows=[r for r in data if r['name']==k]
        print(k,sum(r['alive'] for r in rows),sum(r['precise'] for r in rows),
              *[round(float(np.median([r[u] for r in rows if r['seed13'] in good and r[u]!=None])),4) for u in fields],flush=True)
if __name__=='__main__':
    if '--search' in sys.argv:
        panel({'old':None,'a':None,'b':(13.4,23.,430.,6200.,2.4,1.032,1.01),
               'c':(13.7,19.,820.,4400.,2.6,1.046,.99),'d':(13.2,28.,460.,2100.,2.2,1.025,1.02),
               'e':(14.4,22.,300.,4700.,3.8,1.012,1.),'f':(14.1,20.,420.,6000.,3.65,1.018,1.),
               'g':(14.4,22.,225.,2600.,3.7,1.011,1.)},range(4))
    else:
        result={}
        for known in (True,False):
            group='announced' if known else 'manual'
            print(group)
            rows=panel({'old':None,'new':None},range(100,108),known)
            result[group]=rows
        (HOME13/'paired.json').write_text(encode(result),encoding='utf8')
