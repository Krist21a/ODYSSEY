from pathlib import Path
import sys,os
P13=Path(__file__).resolve().parent
sys.path[:0]=[str(P13),str(P13.parent/'p206'),str(P13.parent/'p212'),str(P13.parent)]
from control206 import run206,balanced
from trial212 import *
P13=Path(__file__).resolve().parent
W13=Path(os.environ.get('ODY_213_RUN',str(P13/'run')))
C12=P13.parent/'p212/cross'
for sub in ['repro','prefix','dev','train','test','weights','film','stress']:(W13/sub).mkdir(exist_ok=True,parents=True)
def old_pre(i,g):return C12/'src'/f'{i}_{g}_prefix.npz'
def reference13(g):return C12/'src'/f'2521100_{g}_full.npz' if g in ('P205','P206') else FIXED
def replay13(g):
    i=2522600
    c=read(C12/f'{i}_{g}_normal.json')
    path=W13/'repro'/f'{g}.npz'
    r=run212(c['case'],reference13(g),dest=path,prefix=old_pre(i,g))
    for k in ('success','contact','peak','impulse','fall','action'):assert r[k]==c['P212'][k]
    put(path.with_suffix('.json'),r)
    return g,r['success'],r['contact'],r['peak'],r['fall']
def jobs13(fn,jobs,log,n=3):
    with ProcessPoolExecutor(n) as ex,(W13/(log+'.log')).open('a',encoding='utf-8') as f:
        for i,r in enumerate(ex.map(fn,jobs)):
            print(i+1,r,file=f,flush=True)
            if i<3 or i%5==4:print(i+1,r,flush=True)
if __name__=='__main__':jobs13(replay13,['P205','P206'],'repro',2)
