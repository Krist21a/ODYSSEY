"""Small diagnostic panel kept apart from the final evaluation."""
from practice import *
from metrics18 import human_score
from concurrent.futures import ProcessPoolExecutor
from actor18 import INIT
def one(job):
    name,p,s=job
    mode=name if name in ('p17e','bridge','cut') else 'actor18'
    r=rollout(s,mode,p)
    return dict(human_score(r),method=name,objective=objective(r)[0])
def screen(weights,path,workers=10):
    poolcases=cases(np.random.default_rng(18261),90,24,True)
    for i,s in enumerate(poolcases):
        s['seed']=2598000+i
    save(path/'samples.json',poolcases)
    jobs=[(name,p,s) for name,p in weights.items() for s in poolcases]
    with ProcessPoolExecutor(workers) as pool:rows=list(pool.map(one,jobs))
    save(path/'dev.json',rows)
    for model in weights:
        a=[x for x in rows if x['method']==model]
        print(model,'mean score',round(np.mean([x['objective'] for x in a]),3),{k:int(sum(x[k] for x in a)) for k in ('alive','precise','pause_ok')})
        print({k:round(float(np.median([x[k] for x in a if x[k]!=None])),3) for k in ('pose_deg','wrist_cm','arm_jerk','switch_jerk','path_mean_cm','error_cm','yaw_deg','peak_deg')})
    return rows
if __name__=='__main__':
    folder=RUN/sys.argv[1]
    weights={'init':INIT,'best':np.load(folder/'best.npy'),'mean':np.load(folder/'mean.npy')}
    print('best',weights['best'].round(3),'mean',weights['mean'].round(3))
    screen(weights,folder/'screen')
