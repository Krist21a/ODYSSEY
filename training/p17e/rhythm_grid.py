from rhythm_fit import *
from rhythm_blend import EXTRA
def run(job):
    p,s=job
    r=rollout(s,'rhythm_blend',p)
    d=stats(r,s)
    t,c,f,l,*_=r
    return [d['n'],d['survival'],d['stop'],d['miss_m'],d['yaw_error_deg'],d['slip_mm'],d['x'],d['y'],d['heading_deg']]
def main():
    import itertools
    seed=np.load(STORE/'v1'/'best.npy')
    poolparams=np.array([np.r_[seed,[side,rot,initial,.68,advance],EXTRA[5:]] for (side,rot,initial,advance) in itertools.product([.9,1.32,1.65],[.72,.94],[-1.39,0.],[.04,.29])])
    cases=specs(1170488,[(.20,.255,235,0,0),(.295,-.21,215,0,0),(.385,.0,214,0,0)])
    with ProcessPoolExecutor(max_workers=4) as pool:
        z=np.asarray(list(pool.map(run,[(p,s) for p in poolparams for s in cases]))).reshape(len(poolparams),len(cases),-1)
    quality=(z[:,:,3]*10.+z[:,:,4]*.045+3.*(1.-z[:,:,1])+1.8*(1.-z[:,:,2])+.002*z[:,:,5]).mean(1)
    ids=np.argsort(quality)
    np.savez(STORE/'grid.npz',params=poolparams,results=z,quality=quality)
    (STORE/'trans').mkdir(exist_ok=True)
    np.save(STORE/'trans'/'best.npy',poolparams[ids[0]])
    for i in ids[:6]:
        print(i,quality[i].round(2),poolparams[i,24:29],z[i].round(2))
if __name__=='__main__':main()
