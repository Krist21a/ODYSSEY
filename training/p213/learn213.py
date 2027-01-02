"""Noise-augmented causal prediction. Only P212 training observations and labels used for fitting."""
from init213 import *
import learn212
evalnet=learn212.evalnet
SEEDS13=(21331,21332,21333)
def noisy(a,scale,rng):
    if not scale:return a.copy()
    x=a.copy()
    x[:,:7]+=rng.normal(0,1.e-5*scale,x[:,:7].shape)
    e=rng.normal(0,.00015*scale,x[:,7:14].shape)
    x[:,7:14]+=e;x[:,14:21]+=np.diff(e,axis=0,prepend=0.)
    x[:,21:]+=rng.normal(0,.001*scale,x[:,21:].shape)
    return x
def smooth(a,n=6):
    c=np.cumsum(np.pad(a,((n,0),(0,0)),mode='edge'),axis=0)
    return (c[n:]-c[:-n])/n
def features13(x):
    a=smooth(x,6)
    return np.c_[a[:,:21],a[:,14:21]**2,smooth(x[:,14:21],12)]
def fit(x,y,dev,truth,seed,name,iters,cls=False,resume=False):
    H=20 if cls else 40;dim=5 if cls else 1
    rng=np.random.default_rng(seed);file=W13/'weights'/f'{name}_{seed}.npz'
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

@lru_cache(maxsize=2)
def nets13(name):return [dict(np.load(W13/'weights'/f'{name}_{s}.npz')) for s in SEEDS13]
def pressure13(raw):
    z=features13(np.asarray(raw))
    return np.maximum(0.,np.mean([evalnet(net,z)[0].ravel() for net in nets13('pressure')],axis=0))
def label13(est):
    x=history212(est)
    return np.mean([evalnet(net,x,True)[0] for net in nets13('label')],axis=0)
def run():
    rng=np.random.default_rng(21301)
    train_x=[];train_y=[];label=[];raw=[];log={}
    for split in ('train','dev'):
        for c in conditions(split):
            p=D12/'data'/(key212(c)+'.npz')
            with np.load(p) as z:
                # Never load the fixture angles, case labels only supervise offline.
                x=z['observed'];f=z['force']
                for sigma in (0.,1.,2.):
                    a=noisy(x,sigma,rng)
                    raw.append(a);label.append(oracle(c))
                    train_x.append(features13(a));train_y.append(smooth(f[:,None]).ravel().clip(0,10))
    X=np.concatenate(train_x);Y=np.concatenate(train_y);s=180*len(raw[0])
    for seed in SEEDS13:
        cur=train(X[:s],Y[:s],X[s::4],Y[s::4],seed,'pressure',1200,False)
        log['pressure_'+str(seed)]=cur;put(W13/'fit.json',log)
        print(seed,cur[0],cur[-1],flush=True)
    hist=np.array([pressure13(a) for a in raw]);label=np.array(label)
    # Train only on traces with a proprioceptive response, several prefix lengths per trajectory.
    a1=[];a2=[]
    for i,trace in enumerate(hist):
        for n in (1100,1180,1260,1380):
            u=trace[:n]
            if np.convolve(u,np.ones(8)/8,mode='valid').max()>.35:
                (a1 if i<180 else a2).append((history212(u),label[i]))
    tx,ty=map(np.array,zip(*a1));vx,vy=map(np.array,zip(*a2))
    for seed in SEEDS13:
        cur=train(tx,ty,vx,vy,seed,'label',300,True)
        log['label_'+str(seed)]=cur;put(W13/'fit.json',log)
        print('label',seed,cur[0],cur[-1],flush=True)
    errors={}
    for n in range(3):
        t=np.array(train_y)[180+n::3];x=np.array(raw)[180+n::3]
        old=np.array([smooth(force212(a)[:,None]).ravel() for a in x])
        new=hist[180+n::3]
        errors[n]={'old_mae':np.mean(abs(t-old)),'new_mae':np.mean(abs(t-new))}
    put(W13/'perception.json',dict(errors=errors,train_count=len(ty),dev_count=len(vy)))
    print(errors)
if __name__=='__main__':run()
