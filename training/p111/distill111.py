"""Distill P1.10's short-horizon planner costs into a small ensemble of two-hidden-layer MLPs.
Offline teacher scores are never included as inputs. Adam, NumPy only.
"""
from core111 import *

def read_data(path):
    records=[json.loads(row) for row in path.read_text(encoding='utf8').splitlines()]
    assert all(row['sha']==digest(OUT/'final.npz') for row in records)
    seeds=[row['seed'] for row in records]
    assert len(seeds)==len(set(seeds))
    pairs=[(r['seed'],p) for r in records for p in r['samples']]
    x=np.array([p['x'] for j,p in pairs],float);s=np.array([p['scores'] for j,p in pairs],float)
    split=np.array([j%9==4 for j,p in pairs])
    assert x.shape[1]==47 and s.shape[1]==10 and np.isfinite(x).all() and np.isfinite(s).all()
    return x,s,split,len(seeds),sum(j%9==4 for j in seeds),sum(row['n'] for row in records)

def soft(y):
    s=np.exp(y-y.max(axis=1,keepdims=True));return s/s.sum(axis=1,keepdims=True)
def target(y):
    # Preserve relative order. Treat a failure as worse than a large trajectory deviation.
    d=y-y.min(axis=1,keepdims=True)
    u=np.log1p(np.minimum(d,8.)/.45)
    u=np.where(y>499.,u+.67,u)
    u-=u.mean(axis=1,keepdims=True)
    return -u
def forward(x,params):
    a,b,c,d,w,g=params
    h=np.tanh(x@a+b);t=np.tanh(h@c+d)
    return t@w+g,t,h
def quality(logits,y):
    k=logits.argmax(1);j=np.arange(len(k))
    chosen=y[j,k];best=y.min(1)
    return dict(n=len(y),agree=float(np.mean(k==y.argmin(1))),
        within_025=float(np.mean(chosen-best<=.25)),unsafe=int((chosen>499.).sum()),
        regret=float(np.minimum(chosen-best,6.).mean()),median=float(np.median(chosen-best)),
        mse=float(np.mean((logits-target(y))**2)))
def fit(x,y,test,seed,epochs=160):
    rng=np.random.default_rng(seed)
    train=np.flatnonzero(~test)
    t=target(y)
    def initializer(n,m):return rng.normal(size=(n,m))*math.sqrt(1.3/(n+m))
    params=[initializer(x.shape[1],48),np.zeros(48),initializer(48,32),np.zeros(32),initializer(32,10),np.zeros(10)]
    m=[p*0. for p in params];v=[p*0. for p in params]
    steps=0;trace=[];best=np.inf;kept=None
    before=quality(forward(x[test],params)[0],y[test])
    for epoch in range(epochs):
        order=rng.permutation(train)
        for j in range(0,len(order),48):
            batch=order[j:j+48];xx=x[batch]
            xx=xx+rng.standard_normal(xx.shape)*.032
            z,b,a=forward(xx,params)
            guess=t[batch]
            # Regression of the entire normalized action-cost vector plus soft-label ranking.
            dz=(.5*(z-guess)+.38*(soft(z*1.75)-soft(guess*1.75)))/len(batch)
            db=(dz@params[4].T)*(1-b*b)
            da=(db@params[2].T)*(1-a*a)
            grads=[xx.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dz,dz.sum(0)]
            steps+=1
            lr=.0032*(.22+.78*(1+math.cos(math.pi*epoch/epochs))*.5)
            for l,g in enumerate(grads):
                if l%2==0:g+=.00048*params[l]
                m[l]=.9*m[l]+.1*g;v[l]=.999*v[l]+.001*g*g
                params[l]-=lr*(m[l]/(1.-.9**steps))/(np.sqrt(v[l]/(1.-.999**steps))+1.e-8)
        if (epoch+1)%5==0:
            metrics=quality(forward(x[test],params)[0],y[test])
            trace.append(dict(epoch=epoch+1,**metrics))
            val=metrics['mse']+.16*metrics['regret']-.085*metrics['within_025']
            if val<best:
                best=val;kept=[a.copy() for a in params];selected=epoch+1
    result=dict(seed=seed,updates=steps,selected=selected,before=before,history=trace)
    return kept,result
def train():
    path=R/'lessons.jsonl'
    x,s,test,n,nt,ticks=read_data(path)
    center=x[~test].mean(0);scale=x[~test].std(0).clip(.004)
    x=np.clip((x-center)/scale,-4.,4.)
    params=[];logs=[]
    for i in range(5):
        p,log=fit(x,s,test,81251+7*i)
        params.append(p);logs.append(log)
    mat=[np.stack(z,axis=0) for z in zip(*params)]
    guesses=np.mean([forward(x,p)[0] for p in params],axis=0)
    data=dict(scenes=n,dev_scenes=nt,teacher_ticks=ticks,train=quality(guesses[~test],s[~test]),dev=quality(guesses[test],s[test]),
        mean_prior=quality(np.tile(target(s[~test]).mean(0),(test.sum(),1)),s[test]),updates=sum(t['updates'] for t in logs),
        seed_modulus=9,teacher_data_sha=digest(path),weights=sum(p.size for p in mat))
    np.savez(R/'student.npz',center=center,scale=scale,**{'p'+str(i):p for i,p in enumerate(mat)})
    data['sha256']=digest(R/'student.npz')
    print(data)
    save(R/'fit.json',data);save(R/'history.json',logs)
if __name__=='__main__':train()
