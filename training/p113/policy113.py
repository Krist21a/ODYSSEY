"""Versions, clean sensor boundary, and deterministic trajectory export."""
from controller113 import *
from release112 import new_policy as previous
from terrain.range_step import Ranging
@lru_cache(maxsize=1)
def gains():
    with np.load(T13/'frozen.npz',allow_pickle=False) as d:
        assert str(d['ref'])==digest(T13/'reference.npz')
        return d['gains']
def policy(name,m,d,p=None,trace=False):
    if name in ('p111','p112'):return previous(name)
    if name=='range112':return Ranging(previous('p112'),m,d)
    if name not in ('p113','causal','old_flow','no_wbc','no_mpc','height','initial'):raise ValueError(name)
    ctl=Controller(INIT if name=='initial' else (gains() if p is None else p),name,True,trace)
    if name=='height':
        from terrain13.height import Heights
        ctl.map=Heights(m,d)
        if trace:
            ctl.maps=[]
            scan=ctl.map.scan
            def log(q):
                r=scan(q);ctl.maps.append(ctl.map.grid.copy());return r
            ctl.map.scan=log
    return ctl
def run13(name,s,p=None,path=None,twin=None):
    with ground(s) as g:
        c=policy(name,g.model,g.data,p,path is not None)
        r=rollout(s,Factory(CommandSource(c,s)),None,path)
    r.angmom=momentum_trace(r)
    if path:
        with np.load(path,allow_pickle=False) as z:out={k:z[k] for k in z.files if k!='policy'}
        if hasattr(c,'servo'):
            side,step,plan3,delta,err=[np.asarray(v) for v in zip(*c.servo.log)]
            assert len(side)==r.n and np.max(err)<1.e-7
            out.update(mpc_side=np.r_[-1,side],mpc_step=np.vstack([np.zeros(2),step]),
               mpc_plan=np.concatenate([np.zeros((1,3,2)),plan3]),wbc_joint=np.vstack([np.zeros(29),delta]),
               wbc_norm=np.r_[0.,np.linalg.norm(delta,axis=1)],dynamics_residual=np.r_[0.,err])
            if hasattr(c,'maps'):out['height_m']=np.asarray(c.maps)
        if twin is not None:out['twin_feet']=twin.ft
        np.savez_compressed(path,**out,angmom=r.angmom,policy=name)
    return r,c
