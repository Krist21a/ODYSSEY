"""Measure the approach before enabling the arm. Never uses the outcome of a held-out episode to tune."""
from session import *
from concurrent.futures import ProcessPoolExecutor
def test(a):
    s,f,v=a
    r=episode(s,f,v,dry=True)
    return r
if __name__=='__main__':
    cases=read(RUN/'cases.json')['train']
    tags=sys.argv[1:] or ['transfer']
    jobs=[(s,f,v) for f in tags for v in [.345,.385] for s in cases]
    with ProcessPoolExecutor(4) as pool:
        out=[]
        for r in pool.map(test,jobs):
            out.append(r)
            print(r['seed'],r['family'],r['speed'],np.round(r['err'],4),r['arrival'],r['fall'],r['door_peak_N'],flush=True)
    put(RUN/('dock_'+'_'.join(tags)+'.json'),out)
