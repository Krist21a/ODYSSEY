"""Development-only ranking. Freeze a single controller across moving, braking and uneven terrain."""
from compare import envs,display
from measures import summarize
from sim17e import *
from concurrent.futures import ProcessPoolExecutor
import argparse
def candidates():
    yield 'old','old',np.zeros(0),'raw'
    yield 'trim_only','old',np.zeros(0),'trim'
    for name in ['flow','combo','rhythm']:
        p=np.load((HERE/'work_rhythm' if name=='rhythm' else RUN/name)/'best.npy')
        yield name,name,p,'trim'
    p=np.load(HERE/'work_rhythm/variants/options.npy')[3]
    yield 'r3','rhythm',p,'trim'
    p=np.load(HERE/'work_rhythm/best.npy')
    p[[0,1,2,5,10]]=[.373,.280,.270,.436,.135]
    yield 'long','rhythm',p,'trim'
    h=np.load(RUN/'dev/first/flow.npy')
    h[6]=.976;h[8]=1.19;h[1]=.305;h[9]=1.63;h[23]=.141
    yield 'early','flow',h,'trim'
def task(job):
    label,g,s=job
    return dict(summarize(rollout(s,'policy17e',label)),group=g,model=label)
def rank(rows):
    ranked={}
    for label in dict.fromkeys(r['model'] for r in rows):
        v=[r for r in rows if r['model']==label]
        flat=[r for r in v if r['terrain']=='flat']
        calm=[r for r in flat if r['group'] in ('calm','change') and r['alive']]
        def med(key):return float(np.median([r[key] for r in calm if r[key] is not None]))
        speed=med('cadence');knee=med('support_knee_deg');acc=med('joint_accel_rms')
        error=med('error_cm')
        # A smooth candidate must be stable and bring both feet to rest. The old
        # control is scored for context, never selected as the motion upgrade.
        success=sum(r['precise'] for r in flat)
        settled=sum(r['stopped'] for r in flat)
        completed=sum(r['done'] for r in flat)
        terr=sum(r['done']+.5*r['precise'] for r in v if r['terrain']!='flat')
        value=(1.2*success+.55*completed+.70*settled+.50*terr
               -.076*max(0,speed-148)-.30*max(0,knee-15)-.47*acc-.95*error-.9*med('pelvis_range_cm'))
        ranked[label]=dict(score=value,precision=success,hold=settled,done=completed,terrain=terr,
                    calm_cm=error,cadence=speed,knee=knee,rms=acc,vertical=med('pelvis_range_cm'))
        print(label,' '.join(str(round(x,2)) for x in ranked[label].values()),flush=True)
    return ranked
def run():
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    path=RUN/'dev'/a.tag;path.mkdir(parents=True,exist_ok=False)
    frozen=RUN/'policies';frozen.mkdir(exist_ok=True)
    jobs=[]
    for label,name,values,mode in candidates():
        file=frozen/(label+'.npz')
        if file.exists():raise FileExistsError(file)
        np.savez(file,family=name,values=values,stop=mode)
        jobs.extend((label,g,s) for g,s in envs())
    with ProcessPoolExecutor(a.workers) as pool:
        data=list(pool.map(task,jobs))
    save(path/'rows.json',data)
    save(path/'rank.json',rank(data))
if __name__=='__main__':run()
