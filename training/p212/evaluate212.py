from trial212 import *
def one(c):
    file=D12/'test'/(key212(c)+'.json')
    if file.exists():return file.stem
    initial=Task(c);initial.begin()
    results={};cache={};n=0
    for method in METHODS:
        a=initial.fork();a.second(method,'clean')
        key=(a.decision['rate'],a.decision['action'],a.decision['braking_tick'])
        dest=None
        if c['seed']==2532300 and method in ('active','fixed'):
            dest=D12/'film'/f"{c['condition']}_{method}.npz"
        if key in cache and not dest:r=dict(cache[key],**a.decision)
        else:
            a.finish();r=a.result(dest)
            cache[key]=r;n+=1
            if method=='active' and ((oracle(c)!=4 and not r['safe_success']) or (oracle(c)==4 and not r['safe'])):
                a.result(D12/'film'/f"fail_{key212(c)}.npz")
        results[method]=r
    old=read(D12/'assisted'/(key212(c)+'.json'));assert old['case']==c
    results['assisted']=old['result']
    put(file,dict(case=c,methods=results,branches=n))
    r=results['active']
    return file.stem,r['action'],r['success'],round(r['peak'],3),round(float(r['impulse']),3)
if __name__=='__main__':jobs212(one,list(conditions('test')),6,'test')
