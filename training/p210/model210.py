"""Reproducible NumPy MLP / Adam with 3 initializations. Proprioception by default."""
from dataset import *
D=R/'models';D.mkdir(exist_ok=True)
SCHEDULE=('early','fixed','fast','passive')
SEEDS=(21051,21052,21053)
ACTIONS=('press','medium','deep','slow','reject')
def oracle(c):
    # Predeclared, calibration-derived action strata, independent of policy outcomes.
    if c['locked'] or c['friction']>=40 or c['damping']>=18:return 4
    if c['friction']>=10:return 2
    if c['damping']>=5:return 3
    if c['friction']>=3:return 1
    return 0
def featurize(a,assist=False):
    # A 200 ms sensor window. Force assistance uses 50 Hz simulated samples.
    a=np.asarray(a[-10:]);return (a if assist else a[:,:-1]).reshape(-1)
def prediction(net,obs):
    w,b,v,u=[net[n] for n in ('w','b','v','u')]
    x=np.clip((obs-net['mean'])/net['std'],-5.,5.)
    h=np.tanh(x@w+b);y=h@v+u
    y=np.exp(y-y.max(axis=-1,keepdims=True))
    return y/y.sum(axis=-1,keepdims=True),x,h
def train(stage,seed,assist=False,restart=False,ticks=160):
    ds=[np.load(p) for p in sorted((R/'data').glob('*.npz'))]
    cases=[json.loads(str(z['case'])) for z in ds]
    x=np.array([featurize(z[stage],assist) for z in ds]);y=np.array([oracle(c) for c in cases])
    mask=np.array([c['split']=='train' for c in cases]);X=x[mask];Y=y[mask]
    assert len(X)>=18
    path=D/f"{stage}_{seed}_{int(assist)}.npz"
    rng=np.random.default_rng(seed)
    net=dict(w=rng.normal(size=(X.shape[1],32))/np.sqrt(X.shape[1]),b=np.zeros(32),
             v=rng.normal(size=(32,len(ACTIONS)))/np.sqrt(32),u=np.zeros(len(ACTIONS)),
             mean=X.mean(0),std=X.std(0).clip(1.e-6))
    keys=['w','b','v','u']
    for k in keys:
        for p in ('m','s'):net[p+k]=np.zeros_like(net[k])
    tick=0
    init=net['w'].copy();curve=[]
    if restart:
        with np.load(path) as cp:
            assert np.array_equal(cp['mean'],net['mean'])
            tick=int(cp['tick']);curve=cp['curve'].tolist()
            for k in net:net[k]=cp[k]
    for step in range(tick+1,ticks+1):
        p,z,h=prediction(net,X)
        loss=-np.log(p[np.arange(len(Y)),Y]+1.e-12).mean()
        delta=(p-np.eye(len(ACTIONS))[Y])/len(Y)
        b_grad=delta@net['v'].T*(1.-h*h)
        grads=[z.T@b_grad,b_grad.sum(0),h.T@delta,delta.sum(0)]
        for k,g in zip(keys,grads):
            m,s=net['m'+k],net['s'+k]
            m[:]=.9*m+.1*g;s[:]=.999*s+.001*g*g
            net[k]-=.006*(m/(1-.9**step))/(np.sqrt(s/(1-.999**step))+1.e-8)
        if step in (1,10,ticks) or step%20==0:
            dev=(prediction(net,x[~mask])[0].argmax(1)==y[~mask]).mean() if (~mask).any() else -1.
            curve.append([step,loss,(p.argmax(1)==Y).mean(),dev,np.linalg.norm(net['w']-init)])
            if step in (1,80,ticks):np.savez(path,**net,tick=step,curve=curve,seed=seed)
    for z in ds:z.close()
    return curve[-1]
def load(stage,assist=False):
    return [dict(np.load(D/f"{stage}_{seed}_{int(assist)}.npz")) for seed in SEEDS]
from functools import lru_cache
load=lru_cache(maxsize=8)(load)
def predict(stage,history,assist=False):
    return np.mean([prediction(net,featurize(history,assist))[0] for net in load(stage,assist)],axis=0)
if __name__=='__main__':
    assert len(list((R/'data').glob('*.npz')))==84
    log=[]
    for assist in (False,True):
        for stage in SCHEDULE:
            for seed in SEEDS:
                r=train(stage,seed,assist,ticks=80)
                r=train(stage,seed,assist,restart=True)
                log.append([stage,seed,assist,*r])
                print(log[-1],flush=True)
                put(R/'fit.json',log)
    path=D/'early_21051_0.npz';a=dict(np.load(path))
    train('early',21051)
    assert all(np.array_equal(v,np.load(path)[k]) for k,v in a.items())
    print('exact resume: OK')
