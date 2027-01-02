from base206 import *
from teacher204 import dataset,fit
def train():
    rows=[]
    x,y,stop=dataset()
    for seed in read(R6/'protocol.json')['seeds']:
        path=R6/f'imit{seed}.npz'
        w0,h=fit(seed,1,path,False);a=np.load(path);start=a['p0'].copy()
        w,h=fit(seed,480,path)
        assert np.array_equal(w,fit(seed,480,None,False)[0])
        row=dict(seed=seed,first=h[0],final=h[-1],delta=float(np.linalg.norm(start-np.load(path)['p0'])),resume=True,sha=sha(path))
        print(row,flush=True);rows.append(row)
    assert np.isfinite(y).all()
    put(R6/'imitation.json',dict(history=rows,train=['07_04','07_05'],decel='16_33',holdout='08_04',phase_bins=len(y),channels=y.shape[1],range=np.ptp(y,axis=0).tolist()))
if __name__=='__main__':train()
