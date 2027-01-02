from trainrecords import *
def oldcontrol13(c,dest=None):
    i,g=c['seed'],c['gait'];prefix=pre13(i,g)
    with np.load(prefix) as a:
        idx=int(np.flatnonzero(a['phase']=='lift')[0])
        early=W13/'prefix'/(id13(c)+'_approach.npz')
        if not early.exists():
            np.savez_compressed(early,ctrl=a['ctrl'][:idx+1],contacts2=a['contacts2'][:10*idx+1])
    ref=reference13(g) if g!='P204' else P13.parent/'p210/cross/traces/2510500_P204_normal_old.npz'
    return run212(c,ref,prefix=early,dest=dest)
def baserun(c):
    p=W13/'test'/('old_'+id13(c)+'.json')
    if p.exists():return id13(c)
    dest=W13/'film'/(id13(c)+'_P212.npz') if c['seed']==2533100 and c['condition'] in ('normal','locked','ood') else None
    r=oldcontrol13(c,dest)
    put(p,dict(case=c,result=r))
    return id13(c),r['success'],r['contact'],r['fall']
def testset():return [c for i,g in fresh() for c in vars13(i,g,'test')]
if __name__=='__main__':
    put(W13/'holdout.json',testset())
    jobs13(baserun,testset(),'baseline',int(sys.argv[1]) if len(sys.argv)>1 else 2)
