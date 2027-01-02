"""One G1 in one MuJoCo world. The command source may announce one upcoming hand gesture."""
from core112 import *
from balance112 import Balance
from motion.transition import Transition
from terrain.ground import GroundAdapter
@lru_cache(maxsize=1)
def weights():
    with np.load(STORE/'final.npz',allow_pickle=False) as z:
        assert str(z['student'])==digest(R/'student.npz') and str(z['reference'])==digest(STORE/'free.npz')
        return z['params']
class Controller(Balance):
    def __init__(self,p=None,mode='p112'):
        super().__init__(weights() if p is None else p)
        self.use_h=mode!='no_h'
        self.moving=mode!='no_blend'
        self.preview_ok=self.moving and mode!='causal'
        if self.moving:self.actor=Transition(self.actor)
        self.ground=None if mode=='no_ground' else GroundAdapter(self)
    def notice(self,change):
        if self.preview_ok and change is not None:self.actor.announce(*change)
    def act(self,e,v=0.,w=0.,cue=0):
        if self.ground:self.ground.before(e)
        out=super().act(e,v,w,cue)
        return self.ground.after(e,out,v,w) if self.ground else out
def new_policy(name,p=None):
    if name=='p110':return Teacher()
    if name=='p111':return Old()
    if name=='arms_off':return FixedArms()
    if name not in ('p112','no_h','no_ground','causal','no_blend'):raise ValueError(name)
    return Controller(p,name)

class Factory:
    def __init__(self,source):self.source=source
    def __call__(self,p):return self.source
    def __reduce__(self):return (str,('p112',))
class CommandSource:
    """Simulator side of the boundary. Only next gesture ID and offset enter notice()."""
    def __init__(self,c,s):
        self.controller=c;self.cues=schedule(s);self.i=0
    @property
    def phase(self):return self.controller.phase
    @property
    def timing(self):return getattr(self.controller,'timing',(0.,0.))
    def act(self,e,v,w,cue):
        c=self.controller
        if getattr(c,'preview_ok',False):c.notice(announcement(self.cues,self.i))
        self.i+=1
        return c.act(e,v,w,cue)
def episode(name,s,p=None,path=None):
    c=new_policy(name,p)
    src=CommandSource(c,s)
    with ground(s):
        r=rollout(s,Factory(src),None,path)
    r.angmom=momentum_trace(r)
    if path:
        # sim19 stores the constructor under 'policy'. Replace it with a public
        # label; use a top-level constructor object to avoid pickling a closure.
        with np.load(path,allow_pickle=False) as archive:data={k:archive[k] for k in archive.files if k!='policy'}
        np.savez_compressed(path,**data,angmom=r.angmom,policy=name)
    return r,c
