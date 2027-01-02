from bc207 import *
from eval207 import deterministic
def dev(arg):return deterministic(*arg)
if __name__=='__main__':
    while len(list((D/'aggregate').glob('*.npz')))<60:time.sleep(2)
    time.sleep(2)
    with ProcessPoolExecutor(8) as ex:
        agg=[np.concatenate(x) for x in zip(*ex.map(samples,sorted((D/'aggregate').glob('*.npz'))))]
        a=np.load(R/'dataset.npz');basicset=[a[k] for k in ['X','Y','F','wt']]
        rows=[]
        for j,(n,seed,reg,wt) in enumerate([(128,207,3.,1.),(192,207,3.,2.),(128,207,.6,1.),(256,400,4.,1.),(128,400,4.,2.)]):
            X,Y,F,W=[np.concatenate((p,q)) for p,q in zip(basicset,agg)]
            W[len(basicset[0]):]*=wt
            w=fit(X,Y,F,W,n,seed,reg);tag=f'agg{j}'
            np.savez(R/(tag+'.npz'),**w)
            cases=[case(2172300+i,[.38,.405,.426,.448][i//4]) for i in range(16)]
            vals=list(ex.map(dev,[(c,tag) for c in cases]))
            row=dict(tag=tag,success=sum(r['success'] for r in vals),fall=sum(r['fall'] for r in vals),average=np.mean([r['max_x'] for r in vals]),n=n,seed=seed,reg=reg,ratio=wt)
            print(row,flush=True);rows.append(dict(**row,records=vals));put(R/'aggdev.json',rows)
        win=max(rows,key=lambda r:(r['success']-r['fall'],r['average']))
        np.savez(R/'aggregated.npz',**load(win['tag']));print('winner',win['tag'])
