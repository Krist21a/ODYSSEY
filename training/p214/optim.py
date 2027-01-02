"""Bounded closed-loop rollout search on the cabinet. Only training branches clone the exact post-door state."""
from control214 import *
from concurrent.futures import ProcessPoolExecutor
import time
@lru_cache(None)
def ready():
    return seed().clone().play(ctrl(INIT),last=960)
def step(p):
    a=ready().clone().play(ctrl(p),first=961,last=1165)
    r=a.report();r.pop('events')
    return r
def score(r):
    arc,con,hold=r['arc'],r['pair'],r['hold']
    return 2.5*r['pwr']+min(arc,.34)*14+min(con,240)/42+min(hold,350)/190-.3*max(0.,r['f']-3)-.8*r['side']-2*max(0.,r['imp']-1.55)-.14*r['imp']-.1*r['f']
std=np.array([.008,.008,.074,.094,.009,.085,0.,3.,4.,.009,.145,.08,.06])
lower=np.array([.009,-.022,-.64,-.146,-.035,-.09,-.074,472.,489.,-.019,-.14,-.16,-.095])
upper=np.array([.06,.019,-.3,.20,.012,.35,-.074,488.,510.,.031,.62,.18,.125])
def experiment(name,n,pop,center,std,seed):
    folder=HERE/'run';folder.mkdir(exist_ok=True)
    rng=np.random.default_rng(seed);history=[];best=-np.inf;start=time.time();sigma=std.copy()
    with ProcessPoolExecutor(6) as ex:
        for gen in range(n):
            batch=np.clip(center+rng.normal(size=(pop,len(std)))*sigma,lower,upper)
            batch[0]=center
            results=list(ex.map(step,batch));cost=np.array(list(map(score,results)));ix=np.argsort(-cost)
            elite=batch[ix[:max(4,pop//6)]]
            center=.24*center+.76*elite.mean(0);sigma=np.maximum(std*.105,.37*sigma+.63*elite.std(0))
            history.extend([dict(j=gen,p=p.tolist(),score=float(sc),r=r) for p,r,sc in zip(batch,results,cost)])
            if cost[ix[0]]>best:
                best=cost[ix[0]];np.savez(folder/(name+'_best.npz'),p=batch[ix[0]],score=best,gen=gen)
            np.savez(folder/(name+'_resume.npz'),center=center,sigma=sigma,gen=gen,rng=json.dumps(rng.bit_generator.state))
            (folder/(name+'.json')).write_text(json.dumps(history))
            print(gen,round(time.time()-start,1),round(cost[ix[0]],2),np.round(batch[ix[0]],4),results[ix[0]],flush=True)
if __name__=='__main__':experiment('train',9,30,INIT,std,2149)
