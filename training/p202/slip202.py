"""Localize the original sphere centre slip proxy in time, and compare with loaded displacement."""
from suite202 import *
def run():
    rows=[]
    for r in read(U/'P20_P201.json')+read(U/'P202.json'):
        if r['group']!='regular':continue
        with np.load(U/'traces'/r['trace']) as a:
            f=a['feet'];d=a['contact'];sec=a['time'][1:]-r['approach_done']
            mask=d[:-1]&d[1:]
            ds=1000*np.linalg.norm(np.diff(f[:,:,:,:2],axis=0),axis=-1)
            v=(ds*mask).sum(2)/np.maximum(mask.sum(2),1)
            assert abs(r['slip_mm']-v.sum()*.5)<1.e-8
            parts=np.searchsorted([-1.0,0.,.48,1.20],sec)
            seg=np.bincount(parts,weights=v.mean(1),minlength=5)
            rows.append(dict(tag=r['tag'],seed=r['seed'],sections=seg))
    result={}
    for tag in ('P20','P201','P202'):
        y=np.stack([r['sections'] for r in rows if r['tag']==tag])
        result[tag]=dict(mean=y.mean(0),median=np.median(y,axis=0),total_mean=y.sum(1).mean(),total_median=np.median(y.sum(1)))
        print(tag,np.round(y.mean(0),2),np.round(y.sum(1).mean(),2))
    put(U/'slip.json',dict(stats=result,rows=rows,boundaries_s=[-1,0,.48,1.2]))
if __name__=='__main__':run()
