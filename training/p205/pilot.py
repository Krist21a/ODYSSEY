from base205 import *
def try5(z):
    c,t,n,e,a=z
    p=policy().copy();p[[0,1,6,8,13]]=t,.525,e,n,a
    r=run203(c,p,dry=True)
    return [c['seed'],t,n,e,a,int(r['arrival']),int(r['fall']),*[round(float(r[k] or 0),3) for k in ('cruise','steady_cm','cadence','stagger','position_error','reversal','sway_cm','extra')]]
if __name__=='__main__':
    jobs=[(c,*param) for param in [(5.86,11.08,.37,.003),(5.74,11.05,.38,.0),(5.95,11.08,.37,.06),(6.,12.04,.347,.09),(6.,12.04,.32,.16),(6.12,12.04,.32,.2),(5.9,11.99,.346,.14)] for c in cfg5()['train'][:3]]
    with ProcessPoolExecutor(6) as ex:
        rows=[]
        for r in ex.map(try5,jobs):
            rows.append(r);put(R5/'pilot.json',rows);print(r,flush=True)
