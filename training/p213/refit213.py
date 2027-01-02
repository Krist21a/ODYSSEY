from trainrecords import *
SEED_R=(21331,21332,21333)
@lru_cache(maxsize=2)
def banks(phase):return [dict(np.load(W13/'weights'/f'{phase}_{seed}.npz')) for seed in SEED_R]
def signal(raw):
    v=smooth(np.asarray(raw)[:,7:14],2)
    return np.r_[np.zeros(8),np.linalg.norm(v[8:]-2*v[4:-4]+v[:-8],axis=1)*1000]
def onset(x):
    f=signal(x)
    candidates=np.flatnonzero(f[650:]>2.6)
    return (int(candidates[0])+650) if len(candidates) else None
def trace13(x,k):
    v=smooth(np.asarray(x)[:,7:14],2)
    sl=v[k-12:k+25]
    change=sl[5:]-sl[:-5]
    magnitude=np.linalg.norm(change,axis=1)*1000
    f=signal(x)[k-2:k+25]
    return np.r_[magnitude.max(),f.max(),magnitude.mean(),np.sqrt(np.mean(f*f)),
        np.mean(np.sort(f)[-4:]),np.mean(np.sort(magnitude)[-5:]),
        np.max(np.abs(change),axis=0)*1000, np.linalg.norm(sl[20:24].mean(0)-sl[:4].mean(0))*1000]
def decide13(x,k):
    z=trace13(x,k)
    return np.mean([evalnet(n,z,True)[0] for n in banks('choose')],axis=0)
def train13():
    rng=np.random.default_rng(21372);sets=[[],[]];missing=0
    for p in sorted((W13/'train').glob('*.npz')):
        with np.load(p) as z:
            c=json.loads(str(z['c']));hist=z['x'];label=oracle(c)
            dev=int(c['seed']==2522606)
            for sig in (0.,.5,1.,1.5,2.):
                for _ in range(6):
                    x=noisy(hist,sig,rng);k=onset(x)
                    if k is None or k>len(x)-25:
                        missing+=1;continue
                    sets[dev].append((trace13(x,k),label))
    x1,y1=map(np.array,zip(*sets[0]));x2,y2=map(np.array,zip(*sets[1]))
    log={'train':len(y1),'validation':len(y2),'missing':missing}
    for seed in SEED_R:
        curve=train(x1,y1,x2,y2,seed,'choose',250,True)
        print(seed,curve[0],curve[-1],flush=True)
        log['choose_'+str(seed)]=curve;put(W13/'domain.json',log)
    checks=[]
    for p in sorted((W13/'train').glob('*.npz')):
        with np.load(p) as z:
            c=json.loads(str(z['c']));x=z['x'];k=onset(x)
            if k is None:continue
            y=decide13(x,k)
            checks.append(dict(name=id13(c),k=k,peak=trace13(x,k)[0],p=np.round(y,3).tolist()))
    put(W13/'identify.json',checks)
if __name__=='__main__':train13()
