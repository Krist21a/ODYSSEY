from pathlib import Path
import sys
J=Path(__file__).resolve().parent
sys.path[:0]=[str(J.parent/'p202'),str(J.parent)]
from hold202 import *
Z=J/'run'
E3=Z/'test'
def regular():
    return [scenario(i,'regular') for i in range(2108300,2108316)]
def baseline(job):
    c,n=job
    dest=E3/'traces'/f"{c['seed']}_{n}.npz"
    if n=='P201':r=guided(c,read(OUT/'plan.json')['selected'],dest=dest)
    else:r=corrected(c,read(A/'calibration.json')['chosen'],dest=dest)
    with np.load(dest) as a:enrich(a,r)
    return dict(tag=n,trace=dest.name,sha=sha(dest),**r)
if __name__=='__main__':
    cfg=read(A/'movie.json')
    sample=corrected(case_list()[-1],cfg['gain'],tail=cfg['result']['tail'])
    assert sample['hash']==cfg['result']['hash'];print('P202 verified',sample['hash'],flush=True)
    jobs=[(c,n) for c in regular() for n in ('P201','P202')]
    put(E3/'baseline_protocol.json',dict(jobs=jobs,inputs=inputs(),policy=sha(Q/'selected.npz'),calibration=sha(A/'calibration.json')))
    data=[]
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(baseline,jobs):
            data.append(r)
            if not r['success']:brief(r)
            if len(data)%8==0:print('baselines',len(data),flush=True)
            put(E3/'baseline.json',data)
