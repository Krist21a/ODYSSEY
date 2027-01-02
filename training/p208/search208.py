"""Antithetic structured policy exploration on real trajectories, separate from PPO."""
from motor208 import *
def quality(r,v,styled):
    return (2*min(r['x']/4,1)-2.5*r['fall']+.13*r['ok']-1.9*min(r['err'],.2)
        -13*abs(r['v']-v)+14*(min(.265,r['gap'])-.2)-.013*abs(r['spm']-108)
        -8*r['std']-5*r['slip']-.09*max(r['bw']-1.35,0)-2*r['sway']
        +1.6*r['style']*styled-6*abs(r['lat']-.031))
def search(name,v,rounds,n,styled,base='match0',start=None):
    path=O/(name+'.json');logs=data(path) if path.exists() else []
    mean=np.array([.9,0.,.01,.24,0.,0.,0.,0.,0.,.02,0.,0.,0.,0.])
    if start:mean=np.array(data(O/(start+'.json'))[-1]['new'])
    sd=np.array([.65,.42,.105,.185,.23,.21,.21,.36,.33,.23,.82,.88,.78,.54])
    with ProcessPoolExecutor(n) as pool:
        for j in range(len(logs),rounds):
            rng=np.random.default_rng(20801+j);t=time.perf_counter()
            if logs:mean=np.array(logs[-1]['new'])
            scale=max(.22,.93**j)
            directions=rng.standard_normal((n,14))*sd*scale
            zs=np.vstack((mean,mean+directions,mean-directions))
            def batch(zs,idx,dist):
                c=case(2181000+j*6+idx,v,dist)
                return list(pool.map(sim,[(c,z,base,styled) for z in zs]))
            a=batch(zs,0,4.);order=np.argsort([-quality(r,v,styled) for r in a])
            sel=order[:n];b=batch(zs[sel],1,5.)
            score=[.5*(quality(a[h],v,styled)+quality(r,v,styled)) for h,r in zip(sel,b)]
            ix=np.argsort(score)[::-1][:4];best=sel[ix[0]]
            new=.2*mean+.8*np.average(zs[sel[ix]],weights=[4,3,2,1],axis=0)
            r=a[best]
            logs.append(dict(epoch=j,origin=mean,new=new,best=zs[best],styled=styled,v=v,base=base,primary=a,secondary=b,selected=sel,score=score,candidates=zs,elapsed=time.perf_counter()-t))
            put(path,logs)
            print(name,j,round(max(score),3),sum(not x['fall'] for x in b),*[round(r[k],3) for k in ['v','spm','gap','style','slip']],round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':search(sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),*sys.argv[6:])
