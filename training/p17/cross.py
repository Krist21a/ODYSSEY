"""Conservative clearance search around an already mobile reference, independent of obstacle type."""
import numpy as np
from clear import Controller as Swing
import terrain
DEFAULT=np.r_[terrain.DEFAULT,np.zeros(5)]
SIGMA=np.r_[terrain.SIGMA,[.012,.018,.009,.012,.008]]
class Controller(Swing):
    def __init__(self,p=None):super().__init__(DEFAULT if p is None else p)
