from pathlib import Path
import sys,os
ROOT5=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT5.parent/'p204'))
from control204 import *
import locomotion203 as L
R5=ROOT5/'run'
def cfg5():
    return dict(train=[scenario(i,'train') for i in range(2150100,2150116)],
      dev=[scenario(i,'tune') for i in range(2151100,2151108)],
      test=[scenario(i,'regular') for i in range(2155100,2155200)],
      paired=16,seeds=[515051,515052,515053],ablation=['P203','P204','P205'],
      extended=[dict(scenario(2156100+i,'extended'),dist=x,request=.43) for i,x in enumerate([4.,4.,8.,8.,20.,20.])],
      prior={str(f.relative_to(T)):sha(f) for f in (Z/'frozen.npz',R4/'frozen.npz',J/'locomotion203.py',W4/'control204.py')},
      design='Independent fresh 100 full trials, first 16 paired with both priors. Natural pacing. Report cruise speed along with gap, cadence, braking and contact. Separate transfer distances.')
def trace5(c,n):return R5/'traces'/f"{c['seed']}_{n}.npz"
def baseline5(job):
    c,n=job;path=trace5(c,n)
    if path.exists():return json.loads(str(np.load(path)['result']))
    r=run203(c,policy(),dest=path) if n=='P203' else run204(c,dest=path)
    return r
if __name__=='__main__':
    cfg=cfg5();put(R5/'protocol.json',cfg)
    with ProcessPoolExecutor(4) as ex:
        rows=[]
        for r in ex.map(baseline5,[(c,n) for c in cfg['test'][:16] for n in ['P203','P204']]):
            rows.append(r);print(r['family'],r['seed'],r['success'],flush=True)
            put(R5/'priors.json',rows)
