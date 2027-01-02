from run213 import *
def extra(job):
    c,mode=job
    p=W13/'stress'/(mode+'_'+id13(c)+'.json')
    if p.exists():return p.stem
    r=episode13(c,mode=mode)
    put(p,dict(case=c,result=r))
    return mode,id13(c),r['action'],r['success'],r['contact'],r['fall'],round(r['peak'],2)
if __name__=='__main__':
    jobs13(extra,[(c,m) for m in ('noise','severe','no_prediction','no_tilt') for c in testset() if c['gait']=='P204' and c['seed']==2533101],'stress',2)
