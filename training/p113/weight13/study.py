"""Small constrained search for steady level walking. Uses only CMU 07_04 and 07_05."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
if __package__:from .transfer import Controller,HERE13 as DIR
else:from transfer import Controller,HERE13 as DIR
from policy113 import ground,rollout,Factory,CommandSource,summarize,np,motion,encode,fingerprint,T13,digest,load
from human.gait_reference import cycle_fit,PHASE
from human.g1_compare import measured_cycles
from concurrent.futures import ProcessPoolExecutor
import sys,time

def reference():
    y,_,info=cycle_fit(('07_04','07_05'))
    return dict(phase=phase(y['root_mid_y_L']),width=y['ankle_width_path_L'].mean(),cadence=info['cycle_medians']['step_rate_spm'],amp=info['cycle_medians']['peak_to_peak_root_mid_y_L'],clips=[c['sha256'] for c in info['clips']])
def phase(y):return float((np.angle(np.mean(y*np.exp(2j*np.pi*PHASE)))/(2*np.pi))%1.)
def scene(seed):
    rng=np.random.default_rng(seed)
    v=[.19,.22,.252][seed%3]
    return motion(seed,[(216 if seed<9760000 else 271,v,0.)],mu=float(rng.uniform(.452,.778)),start=25,stop=95)
def run(job):
    seed,idx,p=job
    s=scene(seed)
    with ground(s) as g:
        if p is None:
            from policy113 import policy
            c=policy('p113',g.model,g.data)
        else:c=Controller(p)
        r=rollout(s,Factory(CommandSource(c,s)))
        m=summarize(r)
        f={'id':idx,'seed':seed,'hash':fingerprint(r),**{k:m[k] for k in ('n','alive','precise','reason','error_cm','peak_deg','slip_mm','path_mean_cm')}}
        if not r.fall:
            mask=(np.arange(r.n+1)>=s['a']+33)&(r.cmd[:r.n+1,0]>.10)
            try:w,t=measured_cycles(g.model,r.q,50.,mask)
            except ValueError:return f
            f.update(phase=phase(w['root_mid_y_L']),width=w['ankle_width_path_L'].mean(),amp=t['root_mid_y_pp_L'],cadence=t['step_rate_spm'],step_m=t['advance_per_step_m'],speed=t['net_speed_mps'],cycles=len(t['intervals']),width_m=t['leg_m']*w['ankle_width_path_L'].mean())
        return f
def batch(pool,params,seeds):
    t=time.perf_counter();allrows=[]
    for row in pool.map(run,[(i,j,p) for j,p in enumerate(params) for i in seeds]):
        allrows.append(row)
        if len(allrows)%len(seeds)==0:
            r=summary(allrows[-len(seeds):])
            print(row['id'],round(time.perf_counter()-t,2),[round(r[k],4) for k in ('alive','precise','error_cm','slip_mm','cadence','width','phase','amp','peak_deg','path_mean_cm')],flush=True)
    return allrows
def summary(rows):
    d={k:float(np.median([r[k] for r in rows if k in r])) if any(k in r for r in rows) else -1. for k in ('error_cm','peak_deg','slip_mm','path_mean_cm','phase','width','amp','cadence','step_m','speed','width_m')}
    d.update({k:sum(r[k] for r in rows) for k in ('alive','precise')})
    return d
def save(key,x):(DIR/(key+'.json')).write_text(encode(x),encoding='utf8')
def screen():
    params=[[0,0,0,0,0],[.016,-.011,0,0,0],[.031,-.016,0,0,0],[.024,-.014,.008,0,0],[.024,-.014,-.008,0,0],[.021,-.018,-.003,-.07,-.009],[.025,-.021,.004,.075,.006],[.046,-.025,0,.03,0],[0,-.017,0,0,0],[.012,-.012,-.001,.018,0]]
    with ProcessPoolExecutor(2) as pool: rows=batch(pool,params,list(range(9740000,9740003)))
    save('screen',dict(reference=reference(),params=params,rows=rows))
if __name__=='__main__' and 'screen' in sys.argv:screen()


def refine():
    stage=load(DIR/'screen.json')
    # Tested width, cadence and lateral-lag directions, plus stride compensation.
    params=[stage['params'][0],stage['params'][4],stage['params'][5],stage['params'][7],
            [.019,-.024,-.008,-.042,.045],[.019,-.024,-.008,-.042,-.045],
            [.012,-.027,-.007,-.068,.062],[.010,-.025,-.008,-.05,-.016],
            [.019,-.031,-.009,-.07,.078],[.022,-.027,-.006,-.05,.032],
            [.017,-.024,-.011,-.092,.085],[.026,-.034,-.009,-.11,.112]]
    with ProcessPoolExecutor(2) as pool:rows=batch(pool,params,list(range(9740100,9740103)))
    save('refine',dict(reference=reference(),params=params,rows=rows))
if __name__=='__main__' and 'refine' in sys.argv:refine()
