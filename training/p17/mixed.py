"""Refine recovery across two unequal pushes and varying traction."""
from lab import params,np
from reflex import Controller as Feedback, SIGMA as STEP
DEFAULT=params('joint')
SIGMA=STEP.copy()*.74
SIGMA[11]=.039
SIGMA[16:19]*=1.5
class Controller(Feedback):
    def __init__(self,p=None):super().__init__(DEFAULT if p is None else p)
