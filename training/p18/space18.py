"""Common paths for the P1.8 G1 experiment, independent of launch directory."""
import os,sys,math,json,time,hashlib
from pathlib import Path
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
HERE=Path(__file__).resolve().parent
TRAIN=HERE.parent
ROOT=TRAIN.parent
RUN=HERE/'run'
EVAL=RUN/'eval'
paths=[str(HERE),str(TRAIN/'p17e'),str(TRAIN/'p17'),str(TRAIN/'p16'),str(TRAIN)]
sys.path[:0]=paths
from sim17e import motion,reference,plan,DT,angle,environment,encode,save,load,mj
sys.path[:0]=paths
import numpy as np
from functools import lru_cache
CUES=['自然步态','右臂示意','左臂示意','右手前探','左手前探','双臂展开','倾身查看','双手收拢']
STAND=np.array([0.]*15+[.2,.2,0.,1.28,0.,0.,0.,.2,-.2,0.,1.28,0.,0.,0.])
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
