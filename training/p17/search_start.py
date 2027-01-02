"""Small population search for mobile starts. Holdout and test cases are excluded."""
from lab import *
from scores import stats
import climb
from field import course
def one(job):
    x,j,g=job
    s=case(39541+g*10+j,.195+(j%3-1)*.009,0.,[],277,23,45,mu=.47+.075*(j%4),terrain=gname(g))
    r=rollout(s,'climb',x)
    d=stats(r,s)
    t=r[0]
    q=t[-1,0]-.45*abs(t[-1,1])-.24*abs(t[-1,3])-.05*d['slip_mm']*.001
    ok=d['success']
    score=4*ok+d['stop']+.8*d['survival']+min(q,1.02)-.5*d['unsafe_contact']+.4*min(1,max(0.,d['rear_x']))
    return [score,d['n'],ok,d['x'],d['y'],d['survival']]
def gname(g):
    return ['riser','high','gap','lane'][g]
def main():
    rng=np.random.default_rng(41121)
    out=RUN/'starts';out.mkdir(exist_ok=True,parents=True)
    options=[]
    for j in range(380):
        p=climb.DEFAULT.copy()
        if j%3==1:p[:18]=params('terrain')
        if j%3==2:p[:23]=params('sweep')
        p+=rng.normal(size=len(p))*climb.SIGMA*rng.uniform(.19,.75)
        p[0]=rng.uniform(.181,.242)
        p[1]=rng.uniform(.43,.63)
        p[2]=rng.uniform(.342,.581)
        p[3]=rng.uniform(.80,1.35)
        p[9]=rng.uniform(.008,.156)
        p[23]=rng.uniform(.92,1.48)
        options.append(p)
    options=np.array(options)
    with ProcessPoolExecutor(max_workers=9) as pool:
        initial=np.array(list(pool.map(one,[(p,1,0) for p in options])))
        print('riser',initial.sum(0),flush=True)
        top=np.argsort(initial[:,0])[-24:]
        batch=np.array(list(pool.map(one,[(options[i],j,g) for i in top for g in (0,1,2,3) for j in (0,2,3)]))).reshape(-1,4,3,6)
        scores=batch[:,:,:,0].mean(2)
        for k in [0,1,2,3]:
            i=np.argmax(scores[:,k])
            print('candidate',gname(k),top[i],np.round(scores[i],3),batch[i,:,:,2].sum(1),flush=True)
        idx=int(top[np.argmax(scores@np.array([.55,.23,.13,.09]))])
        np.save(out/'best.npy',options[idx])
        np.savez(out/'search.npz',candidates=options,grid=initial,refine=top,batch=batch,selected=idx)
        n=int(initial[:,1].sum()+batch[:,:,:,1].sum())
        (out/'search.json').write_text(encode(dict(steps=n,selected=idx,episodes=len(options)+len(top)*12)))
        print('selected',idx,'steps',n,options[idx].round(4))
if __name__=='__main__':main()
