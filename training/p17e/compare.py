"""Small engineering panel, not part of the held-out evaluation."""
from sim17e import *
from measures import summarize
from concurrent.futures import ProcessPoolExecutor
import argparse,importlib
from functools import lru_cache

def envs():
    for i in range(36):
        seed=1461000+i
        w=[0.,.245,-.25,0.][i%4]
        v=[.182,.221,.206,.261,.237,.275,.172,.316][i%8]
        n=163+(i*13)%61
        t=25+n
        pulses=[]
        parts=[(n,v,w)]
        kind='flat'
        if i<8:grp='calm'
        elif i<14:
            grp='change'
            parts=[(78,.176,0),(70,.307,w),(75,.201,-w)] if i%2==0 else [(104,.199,w),(62,0.,0.),(85,.249,-w)]
        elif i<22:
            grp='walk_push'
            pulses=[(64+(i*17)%64,[6.2,8.4,4.6,9.3][i%4],i*65%360)]
        elif i<30:
            grp='brake'
            pulses=[(t+[-5,2,0,4,6,8,-3,1][i-22],[3.6,6.2,5.,7.3][i%4],[0.,20.,180.,225.,-25.,110.,-90.,53.][i-22]+w*n*.02*57.2958)]
        else:
            grp=kind=['sill','shards','riser'][(i-30)//2]
            parts=[(252,[.189,.207][i%2],0.)]
        yield grp,motion(seed,parts,pulses,.48+.08*(i%5),stop=96,terrain=kind)

class Controller:
    def __init__(self,job):
        name,p,stop=job
        if name=='old':
            name='mixed';p=params('mixed')
        obj=lab.policy(name,p)
        if stop is not None:
            from stopper import Controller as Stop
            obj=Stop(stop,obj)
        self.obj=obj
    def act(self,e,v,w):return self.obj.act(e,v,w)
def job(args):
    label,par,g,s=args
    r=rollout(s,'compare',par)
    return dict(summarize(r),group=g,model=label)
def display(rows):
    for k in dict.fromkeys(r['model'] for r in rows):
        print(k,flush=True)
        for g in dict.fromkeys(r['group'] for r in rows):
            v=[r for r in rows if r['group']==g and r['model']==k]
            if not v:continue
            def med(key):
                x=[r[key] for r in v if r['alive'] and r[key]!=None]
                return round(float(np.median(x)),2) if len(x) else None
            print(g,*[sum(r[key] for r in v) for key in ('alive','done','precise')],len(v),*[med(key) for key in ['error_cm','cadence','support_knee_deg','joint_accel_rms','pelvis_range_cm','rotation_rms']],flush=True)
def main():
    c=argparse.ArgumentParser()
    c.add_argument('tag')
    c.add_argument('labels',nargs='+')
    c.add_argument('--workers',type=int,default=5)
    c.add_argument('--subset',default='')
    a=c.parse_args()
    directory=RUN/'dev'/a.tag;directory.mkdir(parents=True,exist_ok=False)
    suite=[]
    for label in a.labels:
        key=label.split('+')[0]
        if key.startswith('r_'):mod='rhythm';p=np.load(HERE/'work_rhythm'/key[2:]/'best.npy')
        elif key=='old':mod='old';p=None
        elif key.startswith('flow'):mod='flow';p=np.load(RUN/key/'best.npy')
        elif key.startswith('combo'):mod='combo';p=np.load(RUN/key/'best.npy')
        else:mod=key;p=None
        stop=np.load(HERE/'work_stop/best.npy') if '+' in label else None
        par=mod,p,stop
        if p is not None:np.save(directory/(label+'.npy'),p)
        suite+=[(label,par,g,s) for g,s in envs() if not a.subset or g in a.subset.split(',')]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(job,suite))
    save(directory/'rows.json',rows)
    display(rows)
if __name__=='__main__':main()
