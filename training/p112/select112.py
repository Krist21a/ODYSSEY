"""Freeze the controller using only the 34 development cases."""
from release112 import *
from balance112 import INIT,LOW,HIGH,reference_weights
from motion.transition import metrics
def measure_h(r):
    ix=np.zeros(r.n+1,dtype=bool)
    for tick,_,_ in r.s['pulses']:ix[tick+1:tick+57]=True
    if not ix.any():ix[:]=True
    h=r.angmom
    local=np.array([local_h(d,q) for d,q in zip(h,r.q)])
    pred=reference_at(r)@reference_weights()
    norm=np.linalg.norm(h[ix],axis=1)
    return dict(h_rms=np.sqrt(np.mean(norm**2)),h_peak=norm.max(),h_p95=np.percentile(norm,95),
                residual=np.sqrt(np.sum((local[ix]-pred[ix])**2,axis=1).mean()))
def scores(x):
    col=lambda k:np.array([s[k] for s in x])
    return {k:float(col(k).mean()) for k in ('alive','precise','done','score','h_rms','residual')}
def review(item):
    label,p,g,s=item
    r,c=episode('p112',s,p)
    d=dict(summarize(r),family=label,suite=g,**measure_h(r),**metrics(r))
    d['score']=3.2*d['alive']+1.65*d['precise']+.7*d['done']+.28*d['stopped']-.2*min(1.,d['error_cm']/12.)-.16*d['residual']-.22*d['h_rms']-.00075*(d['blend_arm_jerk'] or 0.)
    return d
def dependencies():
    return [HERE12/n for n in ('core112.py','balance112.py','release112.py','select112.py','motion/transition.py','terrain/ground.py','fit112.py','train112.py','cases112.py','run/balance/state.npz','run/free.npz','run/final.npz','run/eval/specs.json','run/dev/specs.json')]+[R/'student.npz',R/'final.npz',P/'student111.py',P/'release111.py',HOME/'preview110.py',HOME/'observer110.py',OUT/'final.npz',HERE/'sim19.py',ROOT/'ASTERIA/assets/unitree_g1/g1.xml']
def seal():
    seal111()
    f=load(STORE/'freeze.json')
    for k,h in f['hashes'].items():assert digest(ROOT/k)==h,k
    return f
def select(n):
    seal111()
    base=STORE/'balance'
    f=STORE/'final.npz'
    assert not f.exists()
    a=np.load(base/'best.npy');b=np.load(base/'mean.npy')
    opts={'best':a,'mean':b,'blend':.5*(a+b),'conservative':.5*(INIT+a),'initial':INIT}
    rows=[];ranks={}
    dev=load(STORE/'dev/specs.json')
    initial=digest(HERE12/'terrain/ground.py')
    with ProcessPoolExecutor(n) as pool:
        for k,p in opts.items():
            records=list(pool.map(review,[(k,p,g,s) for g,s in dev]))
            ranks[k]=scores(records);print(k,ranks[k],flush=True);rows+=records
    assert initial==digest(HERE12/'terrain/ground.py')
    key=max(opts,key=lambda k:ranks[k]['score'])
    save(STORE/'dev/selection.json',rows)
    np.savez(f,params=np.clip(opts[key],LOW,HIGH),chosen=key,student=digest(R/'student.npz'),reference=digest(STORE/'free.npz'))
    save(STORE/'freeze.json',dict(chosen=key,ranks=ranks,hashes={p.relative_to(ROOT).as_posix():digest(p) for p in dependencies()}))
    seal();print('frozen',key,digest(f))
if __name__=='__main__':select(int(sys.argv[1]))
