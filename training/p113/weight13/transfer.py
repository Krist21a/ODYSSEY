"""Optional level-walk experiment. Import from weight13.transfer, never patches P1.13."""
from pathlib import Path
import sys,json
HERE13=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE13.parent))
from policy113 import Controller as Frozen,gains
class Controller(Frozen):
    def __init__(self,change=None):
        super().__init__(gains(),'p113',True)
        if change is None:change=json.loads((HERE13/'choice.json').read_text(encoding='utf8'))['params']
        for j,x in zip((0,15,5,4,6),change,strict=True):self.p[j]+=x
        self.normal=self.p.copy()
