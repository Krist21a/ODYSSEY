"""No privileged fields in the causal regressor or decision network; force is a supervised label."""
from samples212 import *
TRAIN_SEEDS=(21261,21262,21263)
def force_design(x):
    x=np.asarray(x)
    # Encoder velocities, finite difference at 2ms and target tracking.
    return np.concatenate([x[:,:21],x[:,21:24],x[:,14:21]**2],axis=1)
def evalnet(net,X,cls=False):
    a=np.clip((X-net['mean'])/net['sd'],-8.,8.);h=np.tanh(a@net['w']+net['b'])
    z=h@net['v']+net['u']
    if cls:
        z=np.exp(z-z.max(axis=-1,keepdims=True));z=z/z.sum(axis=-1,keepdims=True)
    return z,a,h
def estimate(net,x):
    p=evalnet(net,force_design(x))[0].ravel()
    return np.maximum(0.,p)
def history212(v):
    # Observation-only summary, invariant to a small shift of the impact within the window.
    v=np.asarray(v)
    z=np.convolve(v,np.ones(8)/8,mode='same')
    k=min(len(z)-1,int(np.argmax(z>.35))) if z.max()>.35 else len(z)-1
    w=z[k:k+120];w=np.pad(w,(0,120-len(w)))
    return np.r_[z.max(),np.max(w),w.mean(),np.std(w),np.mean(w>.3),w.reshape(6,20).mean(1),
                 np.percentile(z,[90,95,99]),z[-80:].mean(),np.mean(z>.4)]
def fit(x,y,dev,truth,seed,name,iters,cls=False,resume=False):
    H=20 if cls else 40;dim=5 if cls else 1
    rng=np.random.default_rng(seed);file=D12/'models'/f'{name}_{seed}.npz'
    n=dict(w=rng.normal(size=(x.shape[1],H))/np.sqrt(x.shape[1]),b=np.zeros(H),
            v=rng.normal(size=(H,dim))/np.sqrt(H),u=np.zeros(dim),mean=x.mean(0),sd=x.std(0).clip(1.e-8))
    keys=['w','b','v','u'];w0=n['w'].copy()
    for k in keys:
        for t in 'ms':n[t+k]=np.zeros_like(n[k])
    t0=0;curve=[]
    if resume:
        with np.load(file) as old:
            for k in n:n[k]=old[k]
            t0=int(old['tick']);curve=old['curve'].tolist();rng.bit_generator.state=json.loads(str(old['rng']))
    for t in range(t0+1,iters+1):
        idx=np.arange(len(x)) if cls else rng.integers(len(x),size=384)
        z,a,h=evalnet(n,x[idx],cls)
        if cls:
            delta=(z-np.eye(5)[y[idx]])/len(idx)
            loss=-np.log(z[np.arange(len(idx)),y[idx]]+1.e-10).mean()
        else:
            err=z-y[idx,None];loss=(err**2).mean()
            delta=err.clip(-1.5,1.5)/len(idx)
        dh=(delta@n['v'].T)*(1-h*h)
        for k,g in zip(keys,[a.T@dh,dh.sum(0),h.T@delta,delta.sum(0)]):
            m=n['m'+k];s=n['s'+k];m[:]=.9*m+.1*g;s[:]=.999*s+.001*g*g
            n[k]-=(.009 if cls else .005)*(m/(1.-.9**t))/(np.sqrt(s/(1.-.999**t))+1.e-8)
        if t in (1,iters) or t%100==0:
            p=evalnet(n,dev,cls)[0]
            metric=(p.argmax(1)==truth).mean() if cls else np.mean(abs(p.ravel().clip(0)-truth))
            curve.append([t,float(loss),float(metric),float(np.linalg.norm(n['w']-w0))])
    np.savez(file,**n,tick=iters,seed=seed,curve=curve,rng=json.dumps(rng.bit_generator.state))
    return n,curve
def train(x,y,dev,truth,seed,name,end,cls):
    args=(x,y,dev,truth,seed,name)
    fit(*args,end//2,cls)
    n,curve=fit(*args,end,cls,True)
    unbroken,_=fit(*args,end,cls)
    assert all(np.array_equal(n[k],unbroken[k]) for k in n)
    return curve
@lru_cache(maxsize=8)
def ensemble(name):
    return [dict(np.load(D12/'models'/f'{name}_{s}.npz')) for s in TRAIN_SEEDS]
def force212(x):return np.mean([estimate(n,x) for n in ensemble('force')],axis=0)
def pred212(y):
    a=history212(y)
    return np.mean([evalnet(n,a,True)[0] for n in ensemble('action')],axis=0)
if __name__=='__main__':
    xs=[];ys=[];cls=[];caseset=[]
    for part in ('train','dev'):
        for c in conditions(part):
            with np.load(D12/'data'/(key212(c)+'.npz')) as inp:
                xs.append(inp['observed']);ys.append(inp['force']);cls.append(oracle(c));caseset.append(c)
    x=np.array(xs);y=np.array(ys);target=np.array(cls);log={}
    X=force_design(x.reshape(-1,x.shape[-1]));n=60*x.shape[1];Y=y.ravel().clip(0,13.)
    for seed in TRAIN_SEEDS:
        curve=train(X[:n],Y[:n],X[n:],Y[n:],seed,'force',1200,False)
        log['force_'+str(seed)]=curve;put(D12/'fit.json',log)
        print('force',seed,curve[0],curve[-1],flush=True)
    traces=np.array([force212(a) for a in x]);np.savez_compressed(D12/'calib'/'estimate.npz',true=y,estimate=traces)
    xp=np.array([history212(t[:1180]) for t in traces])
    for seed in TRAIN_SEEDS:
        curve=train(xp[:60],target[:60],xp[60:],target[60:],seed,'action',300,True)
        log['action_'+str(seed)]=curve;put(D12/'fit.json',log)
        print('decision',seed,curve[-1],flush=True)
    for i,c in enumerate(caseset):
        p=pred212(traces[i,:1180])
        print(key212(c),np.argmax(y[i]>.15),round(y[i,:1180].max(),2),round(traces[i,:1180].max(),2),cls[i],int(p.argmax()),round(p.max(),2))
