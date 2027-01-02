"""Local experiment entry points. The prior release is read-only."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
TRAIN=HERE.parent
ROOT=TRAIN.parent
PATHS=[str(HERE),*[str(TRAIN/s) for s in ('p18','p17e','p17','p16','')]]
sys.path[:0]=PATHS
from space18 import np,mj,math,hashlib,time,os,json,DT,STAND,CUES,environment,motion,save,load,digest,encode,plan,reference,lru_cache
from sim18 import schedule,demonstration,skeleton
from measures import landing_events,summarize
import actor18
sys.path[:0]=PATHS
RUN=HERE/'run'
EVAL=RUN/'eval'
