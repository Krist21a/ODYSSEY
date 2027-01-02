"""Unscored exploratory grid. Records exact parameters and initial seed for each point."""
from local import *
from concurrent.futures import ProcessPoolExecutor
from reflex import Controller as Basis
from scores import stats
class Controller(Basis):
    def __init__(self,p):
        super().__init__(params('mixed').copy())
        T,K,H,L,y,phase,wgain=p
        self.gait.base.p[:5]=[T,K,H,L,y]
        self.gait.base.phase=phase
        self.gait.base.p[17]=-.044
        self.gait.base.p[21]=.016
        self.gait.p=self.gait.p.copy()
        self.gait.p[0]*=T/.204
        self.gait.p[1]*=T/.204
        self.gait.p[2:4]*=wgain
def test(job):
    p,v,w=job
    s=case(1307431,v,w,[],260,25,67)
    r=lab.rollout(s,'scan',p)
    stat=stats(r,s)
    t,c,f,low=r[:4]
    j=t[50:min(191,len(t))]
    return [*p,v,w,stat['n'],stat['x'],stat['y'],stat['miss_m'],stat['heading_deg'],stat['peak_deg'],stat['slip_mm'],
        (c[50:191].sum(1)==2).mean() if len(j) else 0,100*low[50:191].max() if len(j) else 0,t[-1,4]]
if __name__=='__main__':
    import itertools
    jobs=[((T,K,H,L,y,phase,wgain),v,w) for (T,(K,H),L,y,phase,wgain,(v,w)) in itertools.product(
        [.36,.415,.45,.49],[(.225,.396),(.300,.320)],[.88,1.1],[-.029,-.007,.015],[0.,-1.43],[1.],[(.20,0.),(.34,.235)])]
    with ProcessPoolExecutor(6) as pool:
        d=np.array(list(pool.map(test,jobs)))
    (RUN/'scan').mkdir(parents=True,exist_ok=True)
    np.save(RUN/'scan/scan.npy',d)
    for T in np.unique(d[:,0]):
        a=d[d[:,0]==T];b=a.reshape(-1,2,a.shape[1])
        score=b[:,:,12].mean(1)+.001*b[:,:,15].mean(1)
        print(T,(a[:,9]==260).sum(),a.shape[0])
        print(b[np.argmin(score)].round(3))
