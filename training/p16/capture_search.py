"""Robustify the hand prior on asymmetric fore/aft and diagonal losses of balance."""
import argparse
import fit
from measure import *

def cases(task,rng,it,count,valid=False):
    out=[]
    for j in range(count):
        seed=int(rng.integers(701000,720000) if valid else rng.integers(667000,696000))
        if valid:
            ang,mag=[(180,14.9),(-180,7),(-156,11),(145,14),(-129,9),(125,12),(-131,14),
                     (115,11),(0,8),(0,14),(-23,12),(32,14),(-46,11),(46,14),(65,13),
                     (-90,14),(102,13),(180,12),(175,6),(168,10.5),(104,14.8),(-90,10),
                     (119,13.9),(-117,14.5)][j]
        else:
            ang=(rng.choice([179,179,145,118,124,101,80,45,10])+rng.uniform(-13,13))*rng.choice([1,-1])
            mag=rng.uniform(6. if j==0 else 9.,15.)
        out.append(force(seed,mag,ang,162 if valid else 129,int(rng.integers(31,52))))
    return out

def evaluate(job):
    mod,task,params,case=job
    run=trial(mod,params,case)
    r=evaluate_run(run,case)
    merit=.28*step_score(run,case)+5*r['success']+2.3*r['step_ok']+4*r['stop']
    merit-=.75*min(1.,abs(r['heading']))+.007*r['slip_mm']+.015*r['peak']
    return [merit,r['n'],r['survived'],r['step_ok']]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--generations',type=int,default=20)
    p.add_argument('--workers',type=int,default=9)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    a.mod='balance';a.task='capture';a.id='capture'
    a.pop=14;a.batch=5;a.valid=24;a.interval=4
    a.sigma=.54;a.seed=660002;a.mask='';a.base=''
    fit.make_cases=cases;fit.evaluate=evaluate
    fit.evolve(a)
