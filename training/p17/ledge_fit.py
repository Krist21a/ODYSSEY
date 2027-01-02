import argparse
from train import evolve
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--generations',type=int,default=36)
    p.add_argument('--workers',type=int,default=9)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    a.mod=a.task=a.id='ledge';a.pop=16;a.batch=2;a.valid=10;a.interval=5
    a.sigma=.73;a.seed=17751;a.mask='';a.base=''
    evolve(a)
