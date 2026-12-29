"""Fit curvature response or tune the capture gate using the same CMA implementation."""
import argparse
import fit
from measure import *

def cases(task,rng,it,count,valid=False):
    out=[]
    for j in range(count):
        seed=int(rng.integers(605000,622000) if valid else rng.integers(563000,598000))
        if task=='turn':
            if valid:
                v,w=[(.17,.34),(.17,-.34),(0,.35),(0,-.35),(.20,.42),(.20,-.42),(.24,0),(.16,0)][j%8]
                n=247;stop=51
            else:
                v=0. if j==0 else float(rng.uniform(.13,.23))
                w=float(rng.uniform(.285,.465))*(-1)**(it+j)
                n=int(rng.integers(180,231));stop=40
            out.append(walk(seed,v,w,n,stop,int(rng.integers(19,26))))
        else:
            # Weighted towards the difficult edges of the stance polygon.
            if valid:
                ang,mag=[(180,14),(180,7),(-156,10),(145,14),(-129,9),(125,12),(-131,14),(115,10),
                         (0,8),(0,14),(-23,12),(32,14),(-46,11),(46,14),(-60,10),(65,13)][j%16]
            else:
                ang=([180,145,125,54,34,5][(it+j)%6]+rng.uniform(-11,11))*rng.choice([1,-1])
                mag=rng.uniform(7.5,15.)
            out.append(force(seed,mag,ang,169 if valid else 126,int(rng.integers(29,46))))
    return out

def evaluate(job):
    mod,task,params,case=job
    run=trial(mod,params,case)
    r=evaluate_run(run,case)
    if task=='turn':
        duration=.02*(case['program'][0][1]-case['program'][0][0])
        score=3*r['survived']+1.25*r['stop']+r['both']+.6*r['success']
        score+=2.7*np.exp(-19*r['err_m']/duration)+3.1*np.exp(-10*r['err_rad']/duration)
        score+=3.1*np.exp(-25*abs(r['side'])/duration)-.004*r['slip_mm']/duration
    else:
        score=step_score(run,case)+3*r['success']+1.3*r['step_ok']+1.2*r['stop']-.65*min(1.,abs(r['heading']))
    return [score,r['n'],r['survived'],len(run[4])]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--task',choices=['turn','gates'],required=True)
    ap.add_argument('--generations',type=int,default=24)
    ap.add_argument('--workers',type=int,default=9)
    ap.add_argument('--resume',action='store_true')
    a=ap.parse_args()
    is_turn=a.task=='turn'
    a.mod='move' if is_turn else 'selector'
    a.pop=14 if is_turn else 16
    a.batch=3 if is_turn else 5
    a.valid=8 if is_turn else 16
    a.interval=4
    a.sigma=.56 if is_turn else .74
    a.seed=623705 if is_turn else 623724
    a.mask='';a.base='';a.id=a.task
    fit.make_cases=cases;fit.evaluate=evaluate
    fit.evolve(a)

if __name__=='__main__': main()
