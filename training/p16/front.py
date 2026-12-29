"""Forward reach shares the joint basis with the backward capture step."""
from brace import Controller, SIGMA
from pathlib import Path
import numpy as np

DEFAULT=np.load(Path(__file__).resolve().parent/'run/step1/best.npy')
DEFAULT[[4,5,13,14,21,24,25,27]] *= -1
DEFAULT[27]=.024
DEFAULT[20]=.79
