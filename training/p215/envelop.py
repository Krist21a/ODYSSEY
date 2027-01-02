from fit215 import *
def score(r):
    h,l,m=r['center'];j=r['through'][0]
    pressure=1.2*min(1,r['imp']/2.15)+1.2*max(0,r['f']-4)+11*max(0,r['imp']-2.38)+4*min(4,r['side'])
    grip=3.1*sum(min(1,d/.23) for d in r['digits'])+.012*min(420,r['four'])+.075*min(420,r['five'])+3*(r['five']>=20)
    return grip+min(1,r['travel']/.38)*6+min(1,r['peak']/.50)*4+5*r['pwr']+6*(h>=20)+min(h,185)*.045+min(l,420)*.01+min(m,265)*.014+3*(j>=20)+min(j,130)*.025-pressure
def go(n,pop=32,tag='envelop',resume=False):
    rng=np.random.default_rng(21575);hist=[];best=-1e6;epoch=0
    center=init.copy();center[[0,1,7,8,9,10,11,14,16]]=[.001,.003,.013,.017,.018,-.003,-.023,.014,-.009]
    center=np.load(RUN/'grip_best.npz')['p'].copy();center[8]+=.034;center[14]-=.019;center[9]-=.015
    std=sigma*.35;std[8]=.022;std[14]=.015
    if resume:
        a=np.load(RUN/(tag+'_state.npz'));center=a['center'];std=a['std'];best=float(a['best']);epoch=int(a['epoch']);rng.bit_generator.state=json.loads(str(a['rng']));hist=json.loads((RUN/(tag+'.json')).read_text())[:epoch*pop]
    t=time.time()
    with ProcessPoolExecutor(6) as pool:
        for i in range(epoch,n):
            batch=np.clip(center+rng.normal(size=(pop,len(center)))*std,init-6*sigma,init+6*sigma)
            batch[0]=center;batch[1]=init if not hist else np.load(RUN/(tag+'_best.npz'))['p']
            results=list(pool.map(evaluate,batch));values=np.array([score(x) for x in results]);ix=np.argsort(-values);j=ix[0];elite=batch[ix[:7]]
            center=.21*center+.79*elite.mean(0);std=np.maximum(sigma*.08,.34*std+.66*elite.std(0))
            hist.extend(dict(epoch=i,p=p.tolist(),r=r,score=float(s)) for p,r,s in zip(batch,results,values))
            if values[j]>best:
                best=float(values[j]);np.savez(RUN/(tag+'_best.npz'),p=batch[j],epoch=i,score=best)
            (RUN/(tag+'.json')).write_text(json.dumps(hist))
            np.savez(RUN/(tag+'_state.npz'),epoch=i+1,center=center,std=std,best=best,rng=json.dumps(rng.bit_generator.state))
            print(i+1,round(time.time()-t,1),round(best,2),json.dumps(results[j]),flush=True)
if __name__=='__main__':go(int(sys.argv[1]),resume='--resume' in sys.argv)
