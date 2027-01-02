"""Independent development panel, no final test trial appears in training or selection."""
from practice19 import *
from concurrent.futures import ProcessPoolExecutor
from stride19 import INIT
from metrics18 import human_score
import argparse
def panel(n=24):
    rng=np.random.default_rng(852018)
    batch=cases(rng,100,n,True,'paired')
    base=cases(rng,100,n,True)
    for j in range(n):
        s=base[j] if j%2==0 else batch[j]
        s['seed']=3595090+j
        if j%8==0:s['cues']=[]
        if j%8==3:s=motion(3595090+j,[(212,.28 if j==3 else .218,.0)])
        yield s
def trial(job):
    name,mode,p,s=job
    r=rollout(s,mode,p)
    return dict(human_score(r),**support(r),model=name,score=objective(r)[0])
def med(a,k):
    v=[r[k] for r in a if r[k]!=None]
    return float(np.median(v)) if v else None
def report(data):
    d={}
    for name in dict.fromkeys(x['model'] for x in data):
        a=[x for x in data if x['model']==name]
        live=[x for x in a if x['alive']]
        n=len(a)
        keys=['cadence','advance_cm','com_transfer_cm','hip_amplitude_cm','heel_first','path_mean_cm','peak_deg','switch_jerk','slip_mm','pose_deg','joint_accel_rms']
        d[name]=dict(episodes=n,alive=len(live),precise=sum(x['precise'] for x in a),score=np.mean([x['score'] for x in a]),**{k:med(live,k) for k in keys})
        print(name,[round(float(v),3) if v!=None else None for v in d[name].values()],flush=True)
    return d
def compare(weights,folder,n=24,workers=9):
    folder.mkdir(exist_ok=True,parents=True)
    trials=list(panel(n))
    save(folder/'cases.json',trials)
    jobs=[(name,mode,p,s) for name,(mode,p) in weights.items() for s in trials]
    with ProcessPoolExecutor(workers) as pool:
        data=list(pool.map(trial,jobs))
    save(folder/'rows.json',data)
    summary=report(data)
    save(folder/'summary.json',summary)
    return summary
if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('folder')
    pa.add_argument('--workers',type=int,default=9)
    pa.add_argument('--count',type=int,default=24)
    pa.add_argument('--paired',action='store_true')
    arg=pa.parse_args()
    weights={'p18':('p18',None),'initial':('stride',INIT),'stride':('stride',np.load(RUN/'strideA/best.npy'))}
    if arg.paired:weights['paired']=('paired',weights['stride'][1])
    compare(weights,RUN/arg.folder,arg.count,arg.workers)
