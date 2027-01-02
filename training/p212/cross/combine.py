from pathlib import Path
import sys, numpy as np, json
X=Path(__file__).resolve().parent
sys.path[:0]=[str(X.parents[1]/'p206'),str(X.parents[1]/'p211/cross'),str(X.parents[1])]
from control206 import run206,balanced,put,read,sha,ProcessPoolExecutor
from taper import taper,b5
from p212.trial212 import run212
src=X/'src';tr=X/'traces'
def path6(i,g,part='full'):return src/f'{i}_{g}_{part}.npz'
def cases():
    for i in range(2522600,2522608):
        gen=np.random.default_rng(i)
        for name,d,f in [('normal',(.7,1.5),(.6,2.)),('tight',(2.,3.5),(4.,7.)),('friction',(1.,2.),(14.,20.)),('damping',(6.,8.),(1.,3.)),('locked',(.8,1.5),(.6,1.8)),('overload',(20.,27.),(55.,70.)),('ood',(5.,6.5),(10.,13.5))]:
            yield dict(b5.nominal(i),split='combined',condition=name,locked=name=='locked',damping=float(gen.uniform(*d)),friction=float(gen.uniform(*f)))
def prep(job):
    i,g=job;c=b5.nominal(i);fn=balanced if g=='P205' else run206
    path=path6(i,g)
    if not path.exists():fn(c,dest=path)
    r=json.loads(str(np.load(path)['result']))
    if i!=2521100:
        pre=path6(i,g,'prefix')
        if not pre.exists():fn(c,dry=True,dest=pre)
        if r['success']:np.save(path.with_suffix('.npy'),b5.reference(path))
    return dict(seed=i,gait=g,success=r['success'],fall=r['fall'],cruise=r['cruise'],hash=r['hash'],latency=r['control'])
def test(job):
    g,c=job;i=c['seed'];path=path6(i,g)
    row=dict(gait=g,case=c)
    key=f"{i}_{g}_{c['condition']}"
    out=X/(key+'.json')
    if out.exists():return read(out)
    def dst(tag):return tr/(key+'_'+tag+'.npz') if i==2522600 else None
    if path.with_suffix('.npy').exists():row['P211']=taper(c,path,np.load(path.with_suffix('.npy')),dst('P211'),margin=.005)
    else:row['P211']=dict(success=False,reason='failed nominal approach or calibration')
    t=path6(2521100,g)
    assert json.loads(str(np.load(t)['result']))['success']
    row['P212']=run212(c,t,method='active',dest=dst('P212'),prefix=path6(i,g,'prefix'))
    put(out,row);return row
if __name__=='__main__':
    src.mkdir(exist_ok=True);tr.mkdir(exist_ok=True)
    gs=sys.argv[1:] or ['P205','P206']
    with ProcessPoolExecutor(4) as ex:
        for g in gs:
            start=list(ex.map(prep,[(i,g) for i in [2521100,*range(2522600,2522608)]]))
            print(g,[a['success'] for a in start],flush=True);put(X/(g+'_prep.json'),start)
            for j,row in enumerate(ex.map(test,[(g,c) for c in cases()])):
                if j%7==0:print(g,j,row['P211']['success'],row['P212']['success'],flush=True)
