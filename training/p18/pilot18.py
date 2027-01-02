from sim18 import *
from measures import summarize
from actor18 import INIT
from concurrent.futures import ProcessPoolExecutor
def test(job):
    i,fx,fy,t=job
    p=INIT.copy();p[8:11]=fx,fy,0.
    s=motion(2328451+i,[(109,.19,0),(104,.21,.22),(75,0,0),(125,.23,-.21)])
    seq=[[1,4,6,5],[2,3,7,1],[7,6,3,4]][i]
    s['cues']=[[40+80*j,120+80*j,k] for j,k in enumerate(seq)]
    r=rollout(s,'actor18',p);a=summarize(r)
    return [a['alive'],a['precise'],a['pause_ok'],a['error_cm'],a['peak_deg'],a['yaw_deg'],a['slip_mm'],a['path_mean_cm']]
if __name__=='__main__':
    start=time.perf_counter()
    with ProcessPoolExecutor(9) as pool:
        grid=[(x,y) for x in [-.55,0.,.35,.8,1.4] for y in [-.4,.6]]
        r=np.array(list(pool.map(test,[(i,x,y,0) for x,y in grid for i in range(3)]))).reshape(-1,3,8)
        for a,b in zip(grid,r):print(a,b.mean(0).round(2))
    print('seconds',time.perf_counter()-start)
