import argparse
from train import evolve
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--generations',type=int,default=36)
    p.add_argument('--workers',type=int,default=9)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    a.mod=a.task=a.id='cross';a.pop=14;a.batch=3;a.valid=12;a.interval=6
    a.sigma=.28;a.seed=17711;a.mask='';a.base=''
    evolve(a)
