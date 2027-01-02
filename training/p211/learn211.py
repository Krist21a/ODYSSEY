from collect211 import *
SEED211=(21141,21142,21143)
def encode(hist,nom):
    # A 100 ms history of the actual arm's tracking errors and velocities,
    # differenced from the independently simulated nominal trace.
    z=np.asarray(hist)[-50:,7:21]-nom[-50:,7:21]
    w=z[:,7:]
    return np.r_[np.log1p(np.sqrt(np.mean(w*w,axis=1)).reshape(5,10).mean(1)*1.e4),
        np.arcsinh(np.mean(w[:25],axis=0)*3000.),np.arcsinh(z[-1,:7]*3.e4),
        np.log1p(np.max(abs(w),axis=0)*5000.)]
def xy():
    X=[];Y=[];parts=[]
    for file in sorted((OUT211/'data').glob('contact_*.npz')):
        with np.load(file) as z:
            c=json.loads(str(z['case']));ref=np.load(OUT211/'data'/f"nominal_{c['seed']}.npy")
            X.append(encode(z['history'],ref));Y.append(oracle(c));parts.append(c['split'])
    return np.array(X),np.array(Y),np.array(parts)
def fit(x,y,part,seed,end=200,restart=False):
    fr=(part=='train');p=OUT211/'models'/f'{seed}.npz'
    rng=np.random.default_rng(seed)
    X=x[fr];Y=y[fr]
    net=dict(w=rng.normal(size=(X.shape[1],16))/np.sqrt(X.shape[1]),b=np.zeros(16),
             v=rng.normal(size=(16,5))*.25,u=np.zeros(5),mean=X.mean(0),std=X.std(0).clip(1.e-6))
    keys=['w','b','v','u'];w0=net['w'].copy()
    for k in keys:
        for m in 'ms':net[m+k]=np.zeros_like(net[k])
    tic=0;curve=[]
    if restart:
        with np.load(p) as old:
            tic=int(old['tick']);curve=old['curve'].tolist()
            for k in net:net[k]=old[k]
    for it in range(tic+1,end+1):
        h0,z,h=prediction(net,X);loss=-np.log(h0[np.arange(len(Y)),Y]+1.e-12).mean()
        dy=(h0-np.eye(5)[Y])/len(Y);dh=dy@net['v'].T*(1-h*h)
        for k,g in zip(keys,[z.T@dh,dh.sum(0),h.T@dy,dy.sum(0)]):
            m=net['m'+k];s=net['s'+k];m[:]=.9*m+.1*g;s[:]=.999*s+.001*g*g
            net[k]-=.009*(m/(1-.9**it))/(np.sqrt(s/(1-.999**it))+1.e-8)
        if it==1 or it%10==0:
            dev=prediction(net,x[~fr])[0]
            curve.append([it,float(loss),float((h0.argmax(1)==Y).mean()),float((dev.argmax(1)==y[~fr]).mean()),float(np.linalg.norm(net['w']-w0))])
    np.savez(p,**net,tick=end,curve=curve,seed=seed)
    return net,curve
@lru_cache(maxsize=1)
def weights():return [dict(np.load(OUT211/'models'/f'{k}.npz')) for k in SEED211]
def score211(hist,ref):return np.mean([prediction(n,encode(hist,ref))[0] for n in weights()],axis=0)
if __name__=='__main__':
    x,y,part=xy();print(x.shape)
    assert len(x)==84
    report={}
    for seed in SEED211:
        fit(x,y,part,seed,100)
        n,c=fit(x,y,part,seed,restart=True)
        m,d=fit(x,y,part,seed)
        assert all(np.array_equal(n[k],m[k]) for k in n)
        report[seed]=c;print(seed,c[-1],flush=True)
    p=np.mean([prediction(n,x)[0] for n in weights()],axis=0)
    for k in ['train','dev']:
        print(k,np.eye(5,dtype=int)[y[part==k]].T@np.eye(5,dtype=int)[p[part==k].argmax(1)])
    put(OUT211/'fit.json',report)
