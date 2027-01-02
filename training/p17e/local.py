"""Import pinned P1.6/1.7 dependencies without altering the earlier phases."""
import os, sys, math, json, time, hashlib
from pathlib import Path
for env in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[env]='1'
HERE=Path(__file__).resolve().parent
TRAIN=HERE.parent
ROOT=TRAIN.parent
RUN=HERE/'run'
EVAL=RUN/'eval'
sys.path[:0]=[str(HERE),str(TRAIN/'p17'),str(TRAIN/'p16'),str(TRAIN)]
import numpy as np
import lab, mujoco as mj
from lab import DT,case,params,angle,environment,encode
def load(p):
    return json.loads(p.read_text(encoding='utf8'))
def save(p,value):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(encode(value),encoding='utf8')
