"""Elite resampling for clean low-step clearance, penalizing unintended impacts and excess speed."""
from scores import *
import climb
from field import course
def one(job):
    p,j=job
    kind=['riser','riser','riser','riser','high','gap','lane','riser','high','route'][j]
    s=course(485500+j,kind,.46+.065*(j%5),.186+.006*(j%4))
    if j<2:s['n']=260;s['b']=212
    r=rollout(s,'climb',p)
    d=stats(r,s)
    distance=min(1.,max(d['rear_x'],0.)/.72)
    loss=4*d['success']+2*d['stop']+2.*d['survival']+2.6*d['crossed']+distance-3.6*d['unsafe_contact']
    loss+=1.5*math.exp(-4*abs(d['y'])-.055*d['yaw_error_deg'])-.24*min(3.,d['miss_m'])-.0018*d['slip_mm']
    return [loss,d['n'],d['success'],d['unsafe_contact'],d['x'],d['progress'],d['yaw_error_deg'],d['survival']]
def main():
    dest=RUN/'tread';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'history.npz').exists():raise FileExistsError(dest)
    rng=np.random.default_rng(18741)
    raw=params('curb');sigma=climb.SIGMA.copy()
    sigma[2]=.046;sigma[3]=.089;sigma[23]=.14;sigma[24]=.035
    nsamp=160
    options=raw+sigma*rng.normal(size=(nsamp,len(raw)))*rng.uniform(.12,.55,(nsamp,1))
    options[:,23]+=rng.uniform(-.28,.05,nsamp)
    options[0]=raw
    total=0;count=0
    data={}
    with ProcessPoolExecutor(max_workers=9) as pool:
        for k in range(3):
            tests=[0,1] if k==0 else [0,1,2,3,4,5,6] if k==1 else list(range(10))
            batch=np.array(list(pool.map(one,[(p,j) for p in options for j in tests]))).reshape(len(options),len(tests),8)
            total+=int(batch[:,:,1].sum());count+=len(options)*len(tests)
            score=batch[:,:,0].mean(1)
            elite=np.argsort(-score)[:14 if k==0 else 5]
            print('round',k,'episodes',count,'steps',total,'elite',elite[:3],'best',score[elite[0]],'passes by test',batch[:,:,2].sum(0),flush=True)
            data[f'params{k}']=options;data[f'results{k}']=batch;data[f'elite{k}']=elite
            best=options[elite[0]].copy()
            if k==0:options=options[elite]
            if k==1:options=np.concatenate([options[elite],options[elite[:2]]+sigma*.05*rng.normal(size=(2,len(raw)))])
        np.savez(dest/'history.npz',**data)
        np.save(dest/'best.npy',best)
        (dest/'summary.json').write_text(encode(dict(steps=total,episodes=count,passes=batch[elite[0],:,2],mean_score=float(score[elite[0]]))))
        print('best',best.round(5))
if __name__=='__main__':main()
