from pathlib import Path
import sys, inspect
sys.path[:]=[p for p in sys.path if Path(p).resolve()!=Path(__file__).resolve().parent]
BRAKE_OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(BRAKE_OUT.parents[1]/'p201'))
from guide import *
from p202.brake.control import Brake
src=inspect.getsource(fusion.episode).replace('    plan=Approach','    brake=Brake(m,d,feet,stand,bp)\n    plan=Approach').replace('        lift=slow(','        base_target=ac=brake.act(d,base_target,eta,support,com[-1])\n        lift=slow(').replace('case,z,','case,z,bp,')
ns=dict(vars(fusion),Brake=Brake)
exec(src,ns)
episode202=ns['episode']
test=[None,{},dict(knee=0,roll=0),dict(knee=.75,roll=.0,damping=.12,center=.2),dict(knee=0,roll=.0,damping=-.055,center=-.13),dict(knee=.8,roll=.0,damping=0,center=0)]
def task(job):
    i,k,option,dry,key=job
    if option is not None and key in ('first','second'):
        option={**dict(lead=.17, ramp=.26, roll=.2, knee=.45, damping=.055, center=.13, hipv=.0),**option}
    spec=read(RUN/'cases.json')
    c=(spec['train']+spec['tune'])[i]
    z,v,b=plan(c,selected(),read(OUT/'plan.json')['selected'])
    assert b==0
    dest=BRAKE_OUT/f'{key}_{i}_{k}.npz'
    r=go(c,z,b,speed=v,dest=dest,dry=dry) if option is None else episode202(c,z,option,speed=v,dest=dest,dry=dry)
    with np.load(dest) as a:
        t=a['time']-r['approach_done'];w=(t>-.4)&(t<1.)
        r['sway']=100*np.ptp(a['com'][w,1])
        r['lacc']=np.mean(np.abs(np.diff(np.convolve(a['com'][w,1],np.ones(7)/7,'valid'),2)))/.0004
    r.update(index=i,k=k,option=option,dry=dry)
    return r
def run(key,opts,cases,dry=False):
    out=[]
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(task,[(i,k,op,dry,key) for i in cases for k,op in enumerate(opts)]):
            out.append(r)
            print(r['index'],r['k'],int(r['arrival']),int(r['success']),r['short'],r['count'],np.round([r[x] or 0 for x in ('position_error','lat_acc','jerk','sway','lacc','slip_mm')],3),np.round([[t-r['approach_done'],s*100] for t,s,_ in r['steps_log'][-3:]],2).ravel(),flush=True)
            put(BRAKE_OUT/(key+'.json'),out)
if __name__=='__main__':
    run('first',test,range(3))




