"""Development-only comparison of the CEM solution against faster approaches.
Use both fresh holdout seeds and the movie seed solely AFTER selection."""
from train203 import *
def main():
    with np.load(Z/'selected.npz') as cp:parent=cp['params']
    cases=read(RUN/'cases.json')['tune']
    scout=np.array(read(Z/'stride_dev.json')[-1]['pars'])
    pop=[parent.copy()]
    for t,phase,gap,lead in [(5.86,11.82,.062,.016),(5.94,11.86,.070,.010),(6.06,11.96,.072,.009)]:
        p=scout.copy()
        p[[0,8,3,5]]=t,phase,gap,lead
        p[10:13]=parent[10:13];pop.append(p)
    pop=np.array(pop)
    with ProcessPoolExecutor(8) as ex:
        rows,obj=batch(ex,pop,cases,float(np.load(CP)['ref']))
    for j in range(len(pop)):
        rr=[r for r in rows if r['index']==j]
        print(j,round(obj[j],2),sum(r['success'] for r in rr),np.median([[r[k] or 0 for k in ('step_cm','steady_cm','cruise','sway_cm','stagger','extra','reversal','slip_mm','lead','jerk')] for r in rr],axis=0).round(2),flush=True)
    put(Z/'pace.json',dict(rows=rows,scores=obj,candidates=pop,checkpoint=sha(Z/'selected.npz'),source=sha(Path(__file__))))
    winner=np.argmin(obj)
    np.savez(Z/'frozen.npz',params=pop[winner],index=winner,source=sha(Z/'pace.json'))
if __name__=='__main__':main()
