"""Replay the exact P202 verifier with a read-only post-solve visitor for slip."""
import types,sys,hashlib,json
from pathlib import Path
import numpy as np
import mujoco as mj
T=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(T))
from p202.lab import force, metrics
from p203.lab.whole import extend
from p204.lab.sole import FootMeter
from p204.lab.phase204 import movement


class Visitor:
    def __init__(self,a):
        self.i=0
        self.rows=np.zeros((len(a['time2']),7))
        self.meter=None

    def __getattr__(self,name):
        return getattr(mj,name)

    def origin(self,c):
        m,d,feet,x=force.origin(c)
        self.meter=FootMeter(m,feet)
        assert np.allclose(m.actuator_gear[:,0],1.)
        # Geometry order used for per-foot COP below.
        assert np.allclose(m.geom_pos[feet,0],[[-.05,-.05,.12,.12]]*2)
        return m,d,feet,x

    def mj_step(self,m,d):
        mj.mj_step(m,d)
        self.i+=1
        self.rows[self.i]=self.meter.step(d)

    def replay(self,a):
        # Give the existing verifier a private module scope, without altering its code or globals.
        recur=types.FunctionType(force.replay.__code__,dict(force.replay.__globals__,mj=self,origin=self.origin))
        f=recur(a)
        assert self.i==len(self.rows)-1
        np.testing.assert_allclose(self.rows[:,4:6],f['ground'][:,:,:,2].sum(2)/f['weight'],rtol=1.e-9,atol=1.e-11)
        return f


def load_metrics(a,f,r,h,rows):
    dt=.002
    t=f['time2']; q=a['qpos'];tc=a['time']
    fz=f['ground'][:,:,:,2]/f['weight']
    load=fz.sum(2);front=fz[:,:,2:].sum(2)
    s=r['approach_done']
    dist=q[-1,0]-q[0,0]; total_mm=rows[:,0].sum()*dt*1e3
    r.update(net_m=dist, material_mm=total_mm, material_mm_m=total_mm/dist if dist>.1 else None,
             proxy_mm_m=r['slip_mm']/dist if dist>.1 else None,
             grf_peak_bw=rows[:,1].max(),grf_rise_bw_s=rows[:,6].max(),
             toe_impulse_share=front.sum()/max(1e-9,load.sum()),
             elapsed_ms_p99=np.percentile(a['loop_ms'],99),
             elapsed_over20=int((a['loop_ms']>20.).sum()))
    phases=[]
    if s is None or s<1.8:return phases
    for name,sel in [('pre',t<s-1),('stop',(t>=s-1)&(t<s+1.2)),('post',t>=s+1.2),('cruise',(t>1.)&(t<s-.75))]:
        if not sel.any():continue
        r[name+'_material_mm']=rows[sel,0].sum()*dt*1e3
        r[name+'_grf_bw']=rows[sel,1].max()
        r[name+'_toe_share']=front[sel].sum()/max(1e-9,load[sel].sum())
        r[name+'_double']=np.mean(np.min(load[sel],axis=1)>.02)
        if name=='cruise':
            tt=tc[(tc>1.)&(tc<s-.75)]
            if len(tt)>1:
                x=np.interp(tt[[0,-1]],tc,q[:,0])
                if x[1]-x[0]>.1:
                    same=(t>tt[0])&(t<=tt[-1])
                    r['cruise_material_mm_m']=rows[same,0].sum()*dt*1e3/(x[1]-x[0])
    # Exclude clipped stances at both boundaries; tolerate dropouts <= 12 ms.
    for leg in [0,1]:
        mask=load[:,leg]>.02
        for lo,hi in metrics.spans(~mask):
            if lo and hi<len(t) and hi-lo<=6:mask[lo:hi]=True
        for lo,hi in metrics.spans(mask):
            if lo==0 or hi==len(t) or hi-lo<100 or t[lo]<=1. or t[hi-1]>=s-.75:continue
            k=max(1,(hi-lo)//5)
            p=dict(side='LR'[leg],start=t[lo],stop=t[hi-1])
            for key,ind in [('initial',slice(lo,lo+k)),('mid',slice((lo+hi-k)//2,(lo+hi-k)//2+k)),('terminal',slice(hi-k,hi))]:
                p[key]=front[ind,leg].sum()/load[ind,leg].sum()
            p.update(advance_cm=17.*(p['terminal']-p['initial']),toeoff=int(p['terminal']>.60),heelstrike=int(p['initial']<.40))
            phases.append(p)
    if phases:
        for k in ['initial','mid','terminal','advance_cm','heelstrike','toeoff']:
            r['cop_'+k]=np.mean([z[k] for z in phases])
        r['cop_n']=len(phases)
    seg=(tc>=s-1)&(tc<s+1.2)
    # Differentiate 100ms boxcar-filtered momentum, excluding end transients.
    cv=f['momentum']/f['mass']
    filters=np.stack([metrics.filt(x,5) for x in cv.T],axis=1)
    jerk=np.diff(filters,n=2,axis=0)/.02**2
    if seg[1:-1].any():r['com_stop_jerk_rms']=np.sqrt((jerk[seg[1:-1]]**2).sum(1).mean())
    return phases


def audit(path,tag):
    a=force.load(path);c=json.loads(str(a['scenario']))
    visitor=Visitor(a);f=visitor.replay(a);f['source']=force.digest(path)
    r,e=metrics.measure(a,f)
    r.update(tag=tag,path=path.relative_to(T).as_posix(),initial_hash=hashlib.sha256(a['qpos'][0].tobytes()+a['qvel'][0].tobytes()).hexdigest())
    _,h=extend(a,f,r,e,c)
    movement(a,r,h)
    p=load_metrics(a,f,r,h,visitor.rows)
    return dict(row=r,events=e,phases=p,scenario=c)
