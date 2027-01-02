"""Final acceptance tests on development cases before a separate release evaluation."""
from assess201 import *
def screen(j):
    c,k=j
    r=go(c,selected(),k)
    return dict(gain=k,**r)
if __name__=='__main__':
    cases=read(RUN/'cases.json')['tune']
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(screen,[(c,k) for c in cases for k in (0.,.84,1.02)]))
    put(OUT/'land.json',rows)
    for k in [0.,.84,1.02]:
        data=[r for r in rows if r['gain']==k]
        print(k,sum(r['success'] for r in data),np.median([[r[v] for v in ['short','lead','lat_acc','jerk','slip_mm','position_error']] for r in data],axis=0))
