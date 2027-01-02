"""P205 development comparison. Private function scopes preserve controller sources."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,types,time,argparse,json
import numpy as np
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path[:0]=[str(T),str(T/'p205')]
from p206.stop.early import Early
import control205 as c
from evaluate205 import locked,scenario
from p203.lab.run203 import table,write
from p202.lab.metrics import events,signature
from p204.lab.sole import FootMeter

PARAMS={'original':dict(mode='original'),'beat':dict(mode='beat'),'phase':dict(mode='phase')}

class Tap:
    def __init__(self):
        self.rows=[[0]*7]
        self.meter=None
    def __getattr__(self,k):return getattr(c.mj,k)
    def create(self,case):
        m,d,mon,feet,x,y=c.load_world(case)
        self.meter=FootMeter(m,feet);self.radius=m.geom_size[feet,0]
        return m,d,mon,feet,x,y
    def mj_step(self,m,d):
        c.mj.mj_step(m,d)
        self.rows.append(self.meter.step(d))
    def metrics(self,a,r):
        z=c.metrics(a,r)
        rows=np.asarray(self.rows)
        f=dict(ground=np.zeros((len(rows),2,1,3)),radius=self.radius,time2=a['time2'],touch=np.repeat(a['contact'],10,axis=0)[:len(rows)],weight=1.)
        f['ground'][:,:,0,2]=rows[:,4:6]
        ev=events(a,f)
        if r.get('approach_done'):
            s=r['approach_done']
            sig=signature(ev,s,r['door_contact'] or a['time'][-1])
            z.update({k:sig[k] for k in ['readjust','after_swing_ms','clean_end','anchor_s','last3']})
            sel=(a['time']>s-1)&(a['time']<s+1.2)
            z['lat_cm_exact']=100*np.ptp(a['com'][sel,1])
            win=(a['time2']>s+.18)&(a['time2']<s+.52)
            if win.any():z['min_right_bw']=rows[win,5].min()
            z['material_mm']=2*rows[:,0].sum()
        return z

def clone(f,**kwargs):
    return types.FunctionType(f.__code__,dict(f.__globals__,**kwargs),argdefs=f.__defaults__)

def run(job):
    label,params,seed,dry=job
    assert 2160200<=seed<=2160211
    phase=type('Trial',(Early,),params)
    tap=Tap()
    loop=clone(c.loop205,Landing=phase,mj=tap,load_world=tap.create,metrics=tap.metrics)
    runner=clone(c.run205,loop205=loop)
    r=runner(scenario(seed,'regular'),locked(),variant='capture',dry=dry)
    return dict(label=label,seed=seed,dry=dry,**{k:r.get(k) for k in ('success','fall','arrival','power','stable','readjust','after_swing_ms','clean_end','anchor_s','last3','min_right_bw','cruise','steady_cm','slip_mm','material_mm','lat_cm_exact','brake_sway','position_error','reversal','err','door_peak_N','lever_peak_N','duration','hash')})

def sweep(values,ids,name,dry=False):
    out=[];start=time.monotonic()
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(run,[(key,p,i,dry) for i in ids for key,p in values.items()]):
            out.append(r)
            print(r['seed'],r['label'],r['success'],r['readjust'],[round(r[k] or 0,3) for k in ('lat_cm_exact','slip_mm','position_error','min_right_bw')],flush=True)
            write(O/(name+'.json'),dict(config=values,rows=out,elapsed=time.monotonic()-start))
    table(O/(name+'.csv'),out)

if __name__=='__main__':sweep(PARAMS,range(2160200,2160212),'study')
