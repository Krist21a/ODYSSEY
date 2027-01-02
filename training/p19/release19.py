"""Deployment constructor selects a single frozen configuration for every route."""
from space19 import *
import stride19,transfer19
@lru_cache(maxsize=1)
def weights():
    if (RUN/'final.npz').is_file():
        with np.load(RUN/'final.npz') as z:return str(z['mode']),z['parameters'].copy()
    with np.load(RUN/'policy.npz') as z:return str(z['family']),z['parameters'].copy()
class Controller:
    def __init__(self,p=None):
        family,array=weights() if p is None else p
        if family=='protected':
            import protect19
            self.driver=protect19.Controller(array)
        elif family=='joint':self.driver=transfer19.Controller(array)
        elif family in ('paired','stride'):self.driver=stride19.Controller(array,family)
        else:raise ValueError(family)
        self.phase=self.driver.phase
        self.timing=self.driver.timing
    def act(self,e,v=0.,w=0.,cue=0):
        out=self.driver.act(e,v,w,cue)
        self.phase=self.driver.phase
        self.timing=self.driver.timing
        return out
