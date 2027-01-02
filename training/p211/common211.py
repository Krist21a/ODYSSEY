"""Paired free-base P211 experiments. Original P210 is imported unchanged."""
from pathlib import Path
import os,sys,time
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'p210')]
from trial import *
from concurrent.futures import ProcessPoolExecutor
OUT211=Path(os.environ.get('ODY_211_RUN',str(Path(__file__).resolve().parent/'run')))
OUT211.mkdir(exist_ok=True,parents=True)
for d in ('template','base','data','dev','test','models','film'):(OUT211/d).mkdir(exist_ok=True)
def schedule(part):
    seed,n={'train':(2521100,10),'dev':(2521200,4),'test':(2521300,20)}[part]
    for j in range(n):
        g=np.random.default_rng(seed+j)
        for name,d,f in [('normal',(.7,1.5),(.6,2.)),('tight',(2.,3.5),(4.,7.)),('friction',(1.,2.),(14.,20.)),
                          ('damping',(6.,8.),(1.,3.)),('locked',(.8,1.5),(.6,1.8)),('overload',(20.,27.),(55.,70.)),
                          ('ood',(5.,6.5),(10.,13.5))]:
            if part!='test' and name=='ood':continue
            yield dict(nominal(seed+j),split=part,condition=name,locked=name=='locked',
                       damping=float(g.uniform(*d)),friction=float(g.uniform(*f)))
def fname(c):return str(c['seed'])+'_'+c['condition']
def tmpl(s):return OUT211/'template'/f'{s}.npz'
def gen(s):
    p=tmpl(s)
    if not p.exists():legacy(nominal(s),dest=p)
    r=json.loads(str(np.load(p)['result']))
    assert r['success']
    return s,r['lever_contact'],r['lever_peak_N']
def old(c):
    p=OUT211/'base'/(fname(c)+'.json')
    if not p.exists():
        r=run210(c,tmpl(c['seed']))
        put(p,dict(case=c,result=r))
    return fname(c)
def batch(fn,jobs,n,log):
    with ProcessPoolExecutor(n) as ex, (OUT211/(log+'.log')).open('a',encoding='utf-8') as f:
        for i,r in enumerate(ex.map(fn,jobs)):
            print(i+1,r,file=f,flush=True)
            if i==0 or i%7==6:print(i+1,r,flush=True)
if __name__=='__main__':
    spec={k:list(schedule(k)) for k in ['train','dev','test']}
    put(OUT211/'split.json',spec)
    batch(gen,sorted({c['seed'] for a in spec.values() for c in a}),6,'template')
    batch(old,spec['test'],4,'baseline')
