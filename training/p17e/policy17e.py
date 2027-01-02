"""P1.7E inference. Create a new Controller at each reset, call act every 20 ms."""
from local import *
from functools import lru_cache
import flow,combo,stopper,stoptrim,rhythm
# No case names, seed, geometry, forces, final time or future commands enter this interface.
@lru_cache(maxsize=8)
def frozen(tag='selected'):
    with np.load(RUN/'policies'/(tag+'.npz'),allow_pickle=False) as z:
        return str(z['family']),z['values'].copy(),str(z['stop'])
class Controller:
    def __init__(self,p=None):
        family,z,mode=frozen(p or 'selected') if p is None or isinstance(p,str) else p
        if family=='guard':
            import guard
            self.impl=guard.Controller(z,trim=(mode not in ('raw','transient')),raw=mode=='raw',observe=mode!='no_observer')
        elif family=='combo':
            inner=combo.Controller(z)
            self.impl=inner.base if mode=='raw' else inner if mode=='transient' else stoptrim.AfterStop(inner)
        else:
            base=lab.policy('mixed',params('mixed')) if family=='old' else lab.policy(family,z)
            self.impl=base if mode=='raw' else stopper.Controller(base=base) if mode=='transient' else stoptrim.Controller(base=base)
    def act(self,e,v,w):return self.impl.act(e,v,w)
