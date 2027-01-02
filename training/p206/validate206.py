from train206 import *
def check6(job):
    c,seed,run=job
    net=np.load(R6/f'es{seed}.npz')['w']
    r=run206(c,'ES',net=net,seed=seed)
    return {k:r[k] for k in ['seed','success','fall','travel','cruise','step_cm','cadence','sample_slip','brake_sway','reversal','energy','jerk','style','steps','hash','position_error']}|dict(case=c,netseed=seed,config=run,reward=reward(r))
opts=[{},dict(shift=-.11,arc=.07),dict(shift=-.24,arc=.13),dict(shift=-.04,arc=.08,foot_gain=.32),dict(shift=-.3,relax=.01),dict(shift=-.1,relax=.015,foot_gain=.7)]
def batch(jobs,name,n):
    with ProcessPoolExecutor(n) as ex:
        rows=[]
        for r in ex.map(check6,jobs):
            rows.append(r);put(R6/(name+'.json'),rows)
            if len(rows)%4==0:
                u=rows[-4:];print(name,r['netseed'],r['config'],sum(a['success'] for a in u),*[round(np.median([a[k] for a in u]),3) for k in ['reward','cruise','step_cm','cadence','sample_slip','brake_sway']],flush=True)
if __name__=='__main__':
    jobs=[(dict(scenario(i,'regular'),**opt),61601,j) for j,opt in enumerate(opts) for i in range(2163110,2163114)]
    jobs+=[(dict(flatcase(i,dist),period=p),61601,p) for p in [.455,.466,.474,.485] for dist in [4.,8.] for i in [2163114,2163115]]
    batch(jobs,'devclock',6)
