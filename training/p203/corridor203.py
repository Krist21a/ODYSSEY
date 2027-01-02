"""Supplementary long approach over the same unobstructed contact plane."""
from release203 import *
def route(c,length,steps,period):
    d=c.copy();d['dist']+=length
    p=policy().copy()
    p[0]+=steps*period;p[8]+=steps
    return d,p
def examine(item):
    i,length,n,tempo=item;c=read(RUN/'cases.json')['train'][i]
    d,p=route(c,length,n,tempo)
    r=run203(d,p,dry=True)
    return dict(more=length,n=n,tempo=tempo,**r)
if __name__=='__main__':
    args=[(i,dist,8,t) for dist,t in [(1.83,.458),(1.93,.463),(1.96,.478),(1.88,.49),(1.78,.47),(1.84,.48)] for i in [0,1,5]]
    with ProcessPoolExecutor(6) as ex:
        rows=[]
        for r in ex.map(examine,args):
            print(r['more'],r['tempo'],r['seed'],r['arrival'],r['fall'],np.round([r['step_cm'],r['steady_cm'],r['sway_cm'],r['stagger'],r['position_error'] or .5],3))
            rows.append(r)
        put(Z/'long_dev.json',rows)
