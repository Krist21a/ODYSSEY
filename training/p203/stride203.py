"""Feasibility study of a further two-step reduction, development set only."""
from train203 import *
def test(item):
    i,k,v=item
    c=read(RUN/'cases.json')['train'][i]
    r=run203(c,v,dry=True)
    return dict(id=k,pars=v,**r)
if __name__=='__main__':
    pop=[]
    for tm,N,start,arc in [(5.28,10.08,.388,.0),(5.36,10.14,.395,-.04),(5.44,10.13,.39,.0),(5.55,10.21,.381,-.04),(5.66,10.26,.383,-.018),(5.86,11.82,.37,.025)]:
        v=init.copy()
        v[[0,1,3,6,8,9,13]]=tm,.524,.062,start,N,.28,arc
        pop.append(v)
    with ProcessPoolExecutor(3) as ex:
        rows=[]
        for r in ex.map(test,[(i,k,v) for k,v in enumerate(pop) for i in [0,1,5]]):
            print(r['id'],r['seed'],r['arrival'],np.round([r['step_cm'],r['steady_cm'],r['sway_cm'],r['stagger'],r['position_error'] or .5],3))
            rows.append(r)
        put(Z/'stride_dev.json',rows)
