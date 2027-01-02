"""Align the training controller's latent clock to measured ground contact. No test data."""
import numpy as np,json
from pathlib import Path
D=Path(__file__).resolve().parent
def align():
    out=[];stats=[]
    for file in sorted((D.parent/'rolls').glob('*.npz')):
        with np.load(file) as a:
            c=json.loads(str(a['scenario']))
            assert 2170000<=c['seed']<2171000
            p=a['planner'][:,2]/2
            load=a['contact'].any(-1)
            f=a['feet'].mean(2)
            s=c['side'];right=int(c['right'])
            for k in range(2):
                r=load[:,k]
                for i in range(85,len(p)-85):
                    if r[i] and r[i+1] and not r[i-6:i].any() and f[i,k,0]>f[i,1-k,0]+.06:
                        angle=(p[i]-.5*(k^right))%1
                        out.append([c['seed'],right,k,i,float(angle)])
    data=np.array(out)
    for group in [None,0,1]:
        rows=data if group is None else data[data[:,1]==group]
        phase=np.angle(np.mean(np.exp(rows[:,4]*2j*np.pi)))/(2*np.pi)%1
        x=(rows[:,4]-phase+.5)%1-.5
        stats.append(dict(right=group,n=len(rows),offset=float((-phase)%1),circular_mean=phase,p05_to_p95=(phase+np.quantile(x,[.05,.95])).tolist(),sd_cycles=np.std(x)))
    print(stats)
    (D/'phase.json').write_text(json.dumps(dict(stats=stats,landings=out)),encoding='utf8')
if __name__=='__main__':align()
