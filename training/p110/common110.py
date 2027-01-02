"""Paths for P1.10 under training. All earlier releases remain frozen."""
import sys
from pathlib import Path
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent/'p19'))
from space19 import *
from sim19 import rollout
import release19,protect19
from evaluate19 import fingerprint
sys.path.insert(0,str(HOME))
OUT=HOME/'run'
TEST=OUT/'eval'
FAMILIES=('p18','p19','p110')
def history():
    return load(EVAL/'specs.json')
def old(seed):return next(s for g,c,s in history() if s['seed']==seed)
def run(name,s,path=None):
    if name=='p110':
        from release110 import Controller
        impl=Controller
    elif name=='p19':impl=release19.Controller
    elif name=='p18':impl=name
    else:raise ValueError(name)
    r=rollout(s,impl,None,path)
    if path and name!='p18':
        with np.load(path,allow_pickle=False) as z:data={k:z[k] for k in z.files if k!='policy'}
        np.savez_compressed(path,policy=name,**data)
    return r
