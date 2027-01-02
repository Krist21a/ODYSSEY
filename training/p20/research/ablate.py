"""Post-lock diagnostics on the same 16 cases. No optimisation or selection."""
import sys,os,time,json
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent))
from learn import Residual,episode,put,read,sha,SPEED,D,RUN,np,frozen
class Fixed:
    def __init__(self,mode):
        v=frozen().predict(np.zeros(3))
        if mode=='speed':v[:5]=0.
        self.v=v
    def predict(self,e):return self.v.copy()
def run(job):
    mode,s=job
    return dict(variant=mode,**episode(s,'p115',SPEED,Fixed(mode)))
def main():
    E=RUN/'eval'
    protocol=read(E/'protocol.json');sig=sha(D/'frozen.npz')
    assert sig==protocol['selected']
    specs=read(RUN/'cases.json')['test']
    base=[r for r in read(E/'results.json') if r['policy']=='base' and r['group']=='test']
    learned=[r for r in read(E/'results.json') if r['policy']=='learned' and r['group']=='test']
    assert len(specs)==len(base)==len(learned)==16
    jobs=[(mode,s) for mode in ('speed','fixed') for s in specs]
    a=[];start=time.perf_counter()
    with ProcessPoolExecutor(2) as pool:
        for r in pool.map(run,jobs):
            a.append(r)
            if len(a)%4==0:print(r['variant'],len(a),'elapsed',round(time.perf_counter()-start,1),flush=True)
    assert sha(D/'frozen.npz')==sig
    combined=[base,a[:16],a[16:],learned]
    for pair in zip(*combined):
        assert len(set(row['seed'] for row in pair))==1
        assert len(set(row['position_error'] for row in pair))==1
    summary={};labels=['base','speed','fixed','learned']
    for key in ('door_peak_N','lever_peak_N','duration','power_on','contact_impulse_Ns','max_depth_mm','arm_work'):
        values=np.array([[r[key] for r in rows] for rows in combined])
        summary[key]={'median':dict(zip(labels,np.median(values,axis=1).tolist()))}
        for ix in range(3):
            d=values[3]-values[ix]
            summary[key]['learned_minus_'+labels[ix]]=dict(mean=float(d.mean()),median=float(np.median(d)),lower=int(np.sum(d<0)),unchanged=int(np.sum(d==0)),higher=int(np.sum(d>0)))
        print(key,summary[key],flush=True)
    out=dict(model_sha256=sig,protocol_sha256=sha(E/'protocol.json'),timing_excluded=True,mode='frozen post-hoc',
             params={m:Fixed(m).v.tolist() for m in ('speed','fixed')},success={label:sum(r['success'] for r in rows) for label,rows in zip(labels,combined)},
             falls={label:sum(r['fall'] for r in rows) for label,rows in zip(labels,combined)},summary=summary,extra=a)
    put(H/'ablation.json',out)
    print(out['success'],out['falls'])
if __name__=='__main__':main()
