from sim19 import *
from stride19 import INIT
from concurrent.futures import ProcessPoolExecutor
def pilot(job):
    (T,y),ix=job
    p=INIT.copy();p[0]=T;p[4]=y
    v,w=[(.21,0.),(.25,0.),(.19,.2),(.202,0.)][ix]
    s=motion(3268000+ix,[(218,v,w)],mu=.59,stop=102)
    if ix==3:s['cues']=[[39,124,2],[124,196,4],[196,241,7]]
    a=rollout(s,'p18' if T==0 else 'stride',p)
    m=summarize(a)
    t=a.t[55:min(a.n,243)]
    return np.array([a.n,m['precise'],m['cadence'] or 0.,m['step_cm'] or 0.,m['error_cm'],m['path_mean_cm'] or 0.,
        m['peak_deg'],m['slip_mm'],np.ptp(t[:,1])*100 if len(t) else 0.,a.timing[55:242,0].mean() if len(t) else 0.,
        m['mean_forward_mps'] or 0.,m['joint_accel_rms'] or 0.])
if __name__=='__main__':
    grid=[(0.,1.)]+[(T,y) for T in [.515,.562,.61] for y in [.9,1.16,1.39,1.64,1.9]]
    with ProcessPoolExecutor(8) as pool:
        a=np.array(list(pool.map(pilot,[(z,i) for z in grid for i in range(4)]))).reshape(-1,4,12)
    RUN.mkdir(exist_ok=True,parents=True)
    np.savez(RUN/'pilot.npz',x=grid,y=a)
    for k,r in zip(grid,a):
        print(k,'n / prec / spm / cm / end / path / tilt / slip / lat / ms / v / acc',[round(float(x),3) for x in r.mean(0)])
