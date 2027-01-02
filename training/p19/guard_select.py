"""Generalization screen for short recovery steps, separate from prior and fresh tests."""
from dev19 import *
import protect19
def choose(workers):
    w=RUN/'reflex'
    plans={'ungated':('stride',protect19.BASE),'initial':(protect19.Controller,protect19.INIT),
           'optimized':(protect19.Controller,np.load(w/'best.npy')),'center':(protect19.Controller,np.load(w/'mean.npy'))}
    rng=np.random.default_rng(19422)
    samples=[]
    for j in range(3):
        jobs=protect19.scenarios(rng,100,14,True)
        for i,s in enumerate(jobs):
            s['seed']=4526200+14*j+i
            if j==2 and i%2==0:s['pulses']=[]
        samples.extend(jobs)
    folder=RUN/'safety'
    save(folder/'cases.json',samples)
    args=[(name,m,p,s) for name,(m,p) in plans.items() for s in samples]
    with ProcessPoolExecutor(workers) as pool:
        rows=list(pool.map(trial,args))
    save(folder/'rows.json',rows)
    stats=report(rows)
    save(folder/'summary.json',stats)
    def rank(s):
        return (s['alive'],s['precise'],s['score']-.006*abs(s['cadence']-110.))
    selected=max(plans,key=lambda name:rank(stats[name]))
    mode=array=None
    mode='stride' if selected=='ungated' else 'protected'
    array=plans[selected][1]
    np.savez(RUN/'final.npz',mode=mode,parameters=array)
    save(folder/'choice.json',dict(name=selected,mode=mode,sha256=digest(RUN/'final.npz')))
    print('Mode',mode,selected,flush=True)
if __name__=='__main__':choose(int(sys.argv[1]) if len(sys.argv)>1 else 10)
