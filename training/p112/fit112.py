"""Learn a phase-dependent free-walking angular momentum reference before closed-loop training."""
from core112 import *
def sample(i):
    seed=7601000+i
    rng=np.random.default_rng(seed)
    v=float(rng.uniform(.16,.278));w=0 if i%3==0 else float(rng.uniform(-.23,.23))
    s=motion(seed,[(137,v,w),(83,v*.95,-w*.82)],mu=float(rng.uniform(.44,.79)),start=25,stop=85)
    if i%2:s['cues']=[[26,89,int(rng.integers(1,8))],[89,171,int(rng.integers(1,8))],[171,257,int(rng.integers(1,8))]]
    r=rollout(s,Old)
    h=momentum_trace(r)
    y=np.array([local_h(v,q) for v,q in zip(h,r.q)])
    return reference_at(r),y,r.n,r.fall
def train(n):
    seal111()
    STORE.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(n) as pool:rows=list(pool.map(sample,range(56)))
    def data(a,b):return [np.vstack([z[j] for z in rows[a:b] if not z[3]]) for j in range(2)]
    x,y=data(0,44);u,v=data(44,56)
    # Robust ridge regression via iteratively reweighted least squares.
    w=np.ones(len(x))
    history=[]
    for i in range(8):
        xa=x.T*w
        p=np.linalg.solve(xa@x+4.*np.eye(x.shape[1]),xa@y)
        error=np.linalg.norm(x@p-y,axis=1)
        w=np.clip(.68/np.maximum(.01,error),.13,1.)
        history.append(np.sqrt(np.mean((x@p-y)**2,0)).tolist())
    target=STORE/'free.npz'
    np.savez(target,model=p)
    result=dict(train=len(x),validation=len(u),steps=sum(r[2] for r in rows),falls=sum(r[3] for r in rows),seeds=[7601000,7601055],validation_start=7601044,iterations=history,
      prior_rmse=np.sqrt(np.mean(v*v,0)),fit_rmse=np.sqrt(np.mean((u@p-v)**2,0)),sha256=digest(target))
    save(STORE/'free.json',result);print(encode(result))
if __name__=='__main__':train(int(sys.argv[1]))
