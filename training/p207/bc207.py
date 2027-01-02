from core207 import *
def samples(file):
    a=dict(np.load(file));c=json.loads(str(a['scenario']));r=json.loads(str(a['result']))
    x=[];y=[];rates=[];weights=[];s=State(c)
    cmds=a.get('label',a['ctrl'][1:]);p=a['planner'][:,2]*math.pi
    for i in range(len(p)-1):
        q=a['qpos'][i]
        if tilt(q)>.19 or i>len(p)-63 and r['fall']:break
        f=s.sense(q,a['qvel'][i],a['ctrl'][i],i,p[i])
        x.append(f);y.append(((mirror(cmds[i]) if s.r else cmds[i])-ST)/SC)
        rates.append(p[i+1]-p[i] if i>=25 else .14)
        weights.append((2. if i<95 else 1.)*(.6 if r['fall'] else 1.))
    return np.stack(x),np.stack(y),np.array(rates),np.array(weights)
def generate():
    files=[p for n in ['rolls','noisy'] for p in sorted((D/n).glob('*.npz'))]
    with ProcessPoolExecutor(8) as ex:
        X,Y,F,wt=[np.concatenate(x) for x in zip(*ex.map(samples,files))]
    np.savez(R/'dataset.npz',X=X,Y=Y,F=F,wt=wt)
    return X,Y,F,wt
def fit(X,Y,F,wt,n=180,seed=207,reg=.7):
    rng=np.random.default_rng(seed);W=rng.normal(0,.18,(X.shape[1],n));b=rng.normal(0,.42,n)
    W[:15]*=.45;W[85:]*=.35
    h=np.c_[X,np.tanh(X@W+b)];h1=h.T*wt
    M=h1@h;cross=h1@np.c_[Y,F]
    diag=np.ones(M.shape[0]);diag[85:172]=9;diag[28:85]=.10
    B=np.linalg.solve(M+reg*np.diag(diag),cross)
    err=np.sqrt(np.mean(((h@B[:,:29]-Y)*SC)**2,axis=0))
    return dict(B=B[:,:29],rate=B[:,29],W=W,bias=b,rmse=err)
def check(args):
    n,seed=args;m,feet=world()
    return basic(Brain(load(n)),m,feet,case(seed))
if __name__=='__main__':
    if not (R/'dataset.npz').exists():generate()
    a=np.load(R/'dataset.npz');X,Y,F,wt=[a[k] for k in ['X','Y','F','wt']]
    print(X.shape,Y.shape,F.mean(),flush=True)
    with ProcessPoolExecutor(6) as ex:
        rows=[]
        for j,(n,reg) in enumerate([(128,.34),(0,.4),(256,1.),(128,3.),(320,.15),(128,.03)]):
            w=fit(X,Y,F,wt,n,reg=reg);tag=f'init{j}';np.savez(R/(tag+'.npz'),**w)
            v=list(ex.map(check,[(tag,i) for i in range(2172000,2172006)]))
            rows.append(dict(tag=tag,reg=reg,dev=v,rmse=w['rmse']));put(R/'bc.json',rows)
            print(j,np.round(w['rmse'][:6],4),[round(q['x'],2) for q in v],flush=True)
    win=max(rows,key=lambda r:np.mean([min(q['x'],4.)-4*q['fall']-abs(q['y']) for q in r['dev']]))
    np.savez(R/'bc.npz',**load(win['tag']));print(win['tag'])
