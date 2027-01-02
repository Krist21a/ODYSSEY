"""Post-selection ablation, frozen original cases. No retraining or reselection."""
from common110 import *
from assess110 import checkseal
from release110 import Controller, frozen
from landing110 import INIT
from concurrent.futures import ProcessPoolExecutor
class Fixed(Controller):
    # Preserve identical detector, early joint response and timing. At every
    # event use the trained capture skill without previewing alternatives.
    def choose(self,e,v,w,cue,age):
        self.selected=0
def ablated(job):
    name,s=job
    z,mode=frozen()
    if name=='fixed':r=rollout(s,Fixed)
    elif name=='prior':r=rollout(s,Controller,(INIT,mode))
    else:raise ValueError(name)
    return dict(summarize(r),family=name,hash=fingerprint(r))
if __name__=='__main__':
    checkseal()
    specs=[s for g,c,s in load(TEST/'specs.json') if g=='new']
    assert len(specs)==120
    base=[r for r in load(TEST/'episodes.json') if r['suite']=='new' and r['family']=='p110']
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for name in ('fixed','prior'):
            now=time.perf_counter()
            jobs=[(name,s) for s in specs]
            vals=list(pool.map(ablated,jobs))
            assert [r['seed'] for r in vals]==[r['seed'] for r in base]
            save(TEST/('ablate_'+name+'.json'),vals)
            print(name,round(time.perf_counter()-now,2),sum(r['n'] for r in vals))
            for k in ('alive','precise'):
                print(k,sum(r[k] for r in vals),sum(r[k] for r in base),'wins/losses full',
                    sum(x[k]>y[k] for x,y in zip(base,vals)),sum(x[k]<y[k] for x,y in zip(base,vals)),flush=True)
