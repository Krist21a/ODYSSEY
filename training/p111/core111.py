"""P1.11. Resolve previous releases from their own directories, keep them read-only."""
import sys
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'p110'))
from common110 import *
from release110 import Controller as Teacher, frozen
from sim19 import schedule, demonstration
from observer110 import nominal
from diagnostics import no_push,assess
from tasks110 import panel
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(P))
R=P/'run'
DEST=R/'eval'
NAMES=('p19','p110','p111')
def spec_at(seed,style='learn'):
    rng=np.random.default_rng(seed+712)
    # Random exposure in stride, in a turn, around braking or while changing gesture.
    brake=(seed%5==0 or seed%17==0) if style=='learn' else style=='brake'
    n=int(rng.integers(127,177))
    v=float(rng.uniform(.16,.276))
    w=0. if seed%3==0 else float(rng.uniform(.12,.254))*(1 if seed%2 else -1)
    t=25+n+int(rng.integers(-9,12)) if brake else int(rng.integers(54,n-8))
    phi=rng.uniform(-180,180)
    if seed%7==1:phi=rng.choice([90.,-90.])+rng.uniform(-20,20)+math.degrees((t-25)*w*DT)
    mag=float(rng.uniform(3.8,9.1))
    if style=='brake':
        n+=40;t+=40
        mag=float(rng.uniform(3.8,8.65))
    s=motion(seed,[(n,v,w)],[(t,mag,phi)],float(rng.uniform(.393,.825)),25,102 if style=='brake' else 83)
    if seed%4!=1:
        a,b,c=map(int,rng.permutation(np.arange(1,8))[:3])
        j=34+int(rng.integers(27,61));k=j+int(rng.integers(55,92))
        s['cues']=[[32,j,a],[j,k,b],[k,s['b']+40,c]]
    return s
