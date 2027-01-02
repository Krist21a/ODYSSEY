"""After frozen long trial: speed reserve vs phase-local heading tracking. Fresh seeds."""
from pilot206 import *
import control206 as main
class Local(main.Rolling):
    def update(self,d,contact,com,i):
        v,w=super().update(d,contact,com,i)
        if v<=0:return v,w
        eta=(self.N-i)*.02
        y=self.y*min(1.,i/self.N)
        # Track the target bearing directly, avoid integrating heading rate bias.
        delta=np.clip(1.1*(y-self.lat),-.10,.10)
        sign=1.-2*self.right
        heading=sign*(self.ctrl.pace.th or 0.)
        yaw_rate=np.clip(1.45*(self.angle+delta-heading)+.12*(self.angle-self.hdg),-.09,.09)
        h=slow((i-55)/45)*slow((eta-.35)/.66)
        return v,w+h*(yaw_rate-w)
def experiment(job):
    c,q,save=job
    main.Rolling=Local if q else Rolling
    dst=R6/'reserve'/f"{c['seed']}_{q}.npz" if save else None
    r=run206(c,dest=dst)
    return dict(case=c,q=q,**r)
grid=[(.448,.474,1),(.426,.466,0),(.426,.466,1),(.405,.464,0),(.405,.464,1),(.38,.46,1),(.43,.447,1),(.448,.449,1)]
def batch(name,jobs):
    with ProcessPoolExecutor(10) as ex:
        rows=[]
        for r in ex.map(experiment,jobs):
            rows.append(r);put(R6/(name+'.json'),rows)
            if len(rows)%4==0:
                v=rows[-4:];print(name,len(rows),r['case']['request'],r['q'],sum(x['success'] for x in v),sum(x['fall'] for x in v),*[round(np.median([a[k] for a in v]),3) for k in ['travel','cruise','step_cm','cadence','sample_slip']],flush=True)
    return rows
if __name__=='__main__':
    rows=batch('reserve_dev',[(dict(flatcase(i,12.,v),period=p),q,False) for v,p,q in grid for i in range(2163200,2163204)])
    def score(j):
        a=rows[4*j:4*j+4]
        return (sum(r['success'] for r in a),-sum(r['fall'] for r in a),-np.mean([(r['position_error'] or 1.)+.001*r['sample_slip'] for r in a]))
    j=max(range(len(grid)),key=score);v,p,q=grid[j];put(R6/'reserve_choice.json',dict(request=v,period=p,local=q,index=j))
    batch('reserve_test',[(dict(flatcase(i,20.,v),period=p),q,True) for i in range(2168200,2168220)])
