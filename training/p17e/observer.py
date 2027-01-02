"""Fit a one-tick velocity predictor from unforced development rollouts only."""
from local import *
from sim17e import motion,rollout
from concurrent.futures import ProcessPoolExecutor
def features(q,v,u):
    a,b,c,d=np.moveaxis(q[...,3:7],-1,0)
    ca=1.-2.*(c*c+d*d);sa=2.*(a*d+b*c)
    common=np.stack((1.+a*0.,2*(a*c-b*d),2*(a*b+c*d),v[...,0]*ca+v[...,1]*sa,v[...,1]*ca-v[...,0]*sa),axis=-1)
    return np.concatenate((common,v[...,2:21],q[...,7:22],u[...,:15]-q[...,7:22]),axis=-1)
def change(q,v,new):
    a,b,c,d=np.moveaxis(q[...,3:7],-1,0)
    ca=1.-2.*(c*c+d*d);sa=2.*(a*d+b*c)
    x=new[...,0]-v[...,0];y=new[...,1]-v[...,1]
    return np.stack((ca*x+sa*y,ca*y-sa*x,new[...,3]-v[...,3],new[...,4]-v[...,4]),axis=-1)
def draw(i):
    seed=i+1521000
    rng=np.random.default_rng(seed)
    v=rng.uniform(.147,.299);w=rng.uniform(.15,.30)*(-1 if i%2 else 1)
    parts=[(int(rng.integers(117,207)),v,0. if i%3==0 else w)]
    if i%4==2:parts=[(67,v,0.),(76,.30,w*.6),(71,.173,-w*.8)]
    if i%6==3:parts=[(84,.182,w),(66,0.,0.),(94,v,0.)]
    s=motion(seed,parts,[],rng.uniform(.36,.84),stop=85)
    r=rollout(s,'policy17e','combo')
    x=features(r.q[:-1],r.u[:-1],r.ctrl[1:])
    y=change(r.q[:-1],r.u[:-1],r.u[1:])
    return x,y,r.n,r.fall
if __name__=='__main__':
    path=RUN/'observer';path.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(8) as pool:
        data=list(pool.map(draw,range(52)))
    x,y=[np.concatenate([d[i] for d in data[:40] if not d[3]]) for i in (0,1)]
    test,labels=[np.concatenate([d[i] for d in data[40:] if not d[3]]) for i in (0,1)]
    coeff=np.linalg.solve(x.T@x+.025*np.eye(x.shape[1]),x.T@y)
    np.save(path/'weights.npy',coeff)
    result=dict(steps=sum(d[2] for d in data[:40]),validation_steps=sum(d[2] for d in data[40:]),
                fitted=len(x),tested=len(labels),dimensions=coeff.shape,ignored_falls=sum(d[3] for d in data),
                without=np.sqrt(np.mean(labels**2,axis=0)),validation_rmse=np.sqrt(np.mean((test@coeff-labels)**2,axis=0)),
                quantiles=np.quantile(np.linalg.norm((test@coeff-labels)[:,:2],axis=1),[.5,.9,.98,.995,.999]))
    save(path/'fit.json',result)
    print(result)
