from phaseppo import *
def policy(w):return {k:w[k] for k in ['W','B','bias','rate']}
def export(w):
    a=policy(w);a.update(B=w['B'][:,:29],rate=w['B'][:,29]*.1);return a
def assess(job):
    c,w=job;m,feet=plant();r=basic(Brain(w),m,feet,c,1100)
    return r
def select(rows):
    return np.mean([min(r['x'],4.)-3*r['fall']-2*min(.5,abs(r['y']))+2*(r['stop']>=0 and not r['fall'] and r['tilt']<.065) for r in rows])
def stage(folder,rounds,seed=20752,style_on=True,n=12,start='aggregated',lr=.000009):
    root=R/folder;root.mkdir(exist_ok=True);ck=root/'latest.npz'
    rng=np.random.default_rng(seed)
    best=-100.;hist=[];first=0;it=0
    if ck.exists():
        w=dict(np.load(ck));meta=json.loads(str(w.pop('meta')));rng.bit_generator.state=meta['rng']
        first=meta['epoch'];it=meta['updates'];best=meta['best'];hist=data(root/'history.json')[:first]
        assert seed==meta['seed'] and style_on==meta['style']
    else:
        w=init(seed,policy(load(start)))
    g=np.load(D/'teacher/gait.npz');style=np.c_[g['q'],g['contact']] if style_on else None
    init_time=time.perf_counter()
    with ProcessPoolExecutor(n) as ex:
        for epoch in range(first+1,rounds+1):
            now=time.perf_counter();sig=np.full(30,.012 if epoch<=12 else .010)
            sig[15:29]=.026;sig[29]=.026;sig[12:15]=.021;sig[[1,5,7,11]]*=.72
            p=policy(w);jobs=[]
            for j in range(n):
                i=21730000+(seed%100)*10000+epoch*32+j
                v=[.38,.405,.405,.405,.426,.448][(j//2+epoch)%6]
                c=case(i,v,float(rng.uniform(2.85,5.1)))
                jobs.append((c,p,sig,int(rng.integers(1,2**31)),340 if epoch<3 else 920,style))
            rolls=list(ex.map(trial,jobs));elapsed=time.perf_counter()-now
            it,info=optimize(w,rolls,sig,it,rng,lr)
            ep=[b[-1] for b in rolls]
            row=dict(epoch=epoch,episodes=ep,rollout_s=elapsed,workers=n,worker_seconds=sum(a['seconds'] for a in ep),fall=sum(a['fall'] for a in ep),x_mean=np.mean([a['x'] for a in ep]),**info)
            if epoch%4==0 or epoch==1:
                dev=list(ex.map(assess,[(case(2172010+j,[.38,.405,.405,.426,.448,.405][j//2%6]),export(w)) for j in range(12)]))
                row.update(dev=dev,score=select(dev))
                if row['score']>best:
                    best=row['score'];np.savez(root/'best.npz',**export(w),epoch=epoch);np.savez(root/'best_train.npz',**w,epoch=epoch)
            row['seconds']=time.perf_counter()-now;hist.append(row)
            put(root/'history.json',hist)
            meta=dict(seed=seed,epoch=epoch,updates=it,best=best,rng=rng.bit_generator.state,style=style_on,lr=lr,workers=n,start=start)
            np.savez(root/'tmp.npz',**w,meta=json.dumps(meta));(root/'tmp.npz').replace(ck)
            if epoch==1 or epoch%8==0:np.savez(root/f'{epoch:03}.npz',**w,meta=json.dumps(meta))
            print(folder,epoch,it,row['samples'],round(row['x_mean'],2),row['fall'],round(row['kl'],4),round(row['weight_delta'],6),round(row.get('score',-1),2),round(row['seconds'],1),flush=True)
if __name__=='__main__':
    stage(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),bool(int(sys.argv[4])),int(sys.argv[5]),*sys.argv[6:])
