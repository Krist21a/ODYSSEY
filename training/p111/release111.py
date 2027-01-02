from core111 import *
from student111 import Controller as Student,Plain,NoArm
@lru_cache(maxsize=1)
def active():
    with np.load(R/'final.npz',allow_pickle=False) as z:
        if digest(R/'student.npz')!=str(z['student']):raise ValueError('student changed')
        return z['coordination'].copy()
class Controller(Student):
    def __init__(self,p=None):super().__init__(active() if p is None else p)
class FixedArms(NoArm):
    def __init__(self,p=None):super().__init__(active())
def driver(name):
    return {'p19':release19.Controller,'p110':Teacher,'p111':Controller,
            'student':Plain,'no_arms':FixedArms,'init':Student}[name]
def episode(name,s,file=None):
    r=rollout(s,driver(name),None,file)
    if file:
        with np.load(file,allow_pickle=False) as z:data={k:z[k] for k in z.files if k!='policy'}
        np.savez_compressed(file,policy=name,**data)
    return r
