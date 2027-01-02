"""Additional independent trials following the standard combined benchmark."""
from finalprep import *
import types
EXTRA=X5/'endstroke'
def cases_new():
    for i in range(2521700,2521708):
        g=np.random.default_rng(i)
        for name,d,f in [('normal',(.7,1.5),(.6,2.)),('tight',(2.,3.5),(4.,7.)),('friction',(1.,2.),(14.,20.)),('damping',(6.,8.),(1.,3.)),('locked',(.8,1.5),(.6,1.8)),('overload',(20.,27.),(55.,70.)),('ood',(5.,6.5),(10.,13.5))]:
            yield dict(b5.nominal(i),split='endstroke',condition=name,locked=name=='locked',damping=float(g.uniform(*d)),friction=float(g.uniform(*f)))
def make_new(i):
    return types.FunctionType(prep.__code__,dict(prep.__globals__,FINAL5=EXTRA))(i)
if __name__=='__main__':
    EXTRA.mkdir(exist_ok=True)
    a5.put(EXTRA/'cases.json',list(cases_new()))
    with ProcessPoolExecutor(6) as ex:
        rows=list(ex.map(make_new,range(2521700,2521708)))
        a5.put(EXTRA/'source.json',rows)
        print([r['success'] for r in rows])
