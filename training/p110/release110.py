"""One frozen policy per episode. Inference consumes no episode metadata."""
from common110 import *
import preview110

@lru_cache(maxsize=1)
def frozen():
    with np.load(OUT/'final.npz',allow_pickle=False) as data:
        return data['weights'].copy(),str(data['method'])

class Controller(preview110.Controller):
    def __init__(self,p=None):
        super().__init__(frozen() if p is None else p)
        self.plan_ms=[]
    def choose(self,e,v,w,cue,age):
        start=time.perf_counter()
        super().choose(e,v,w,cue,age)
        self.plan_ms.append((time.perf_counter()-start)*1000.)
