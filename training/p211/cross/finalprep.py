"""True joint transfer: fresh gait + proprioceptive identification + compliant adjustment."""
from prepare import *
from balance205 import balanced
FINAL5=X5/'combined'
def combined_cases():
    for i in range(2521600,2521608):
        g=np.random.default_rng(i)
        for name,d,f in [('normal',(.7,1.5),(.6,2.)),('tight',(2.,3.5),(4.,7.)),('friction',(1.,2.),(14.,20.)),('damping',(6.,8.),(1.,3.)),('locked',(.8,1.5),(.6,1.8)),('overload',(20.,27.),(55.,70.)),('ood',(5.,6.5),(10.,13.5))]:
            yield dict(b5.nominal(i),split='combined',condition=name,locked=name=='locked',damping=float(g.uniform(*d)),friction=float(g.uniform(*f)))
def prep(i):
    src=FINAL5/f'{i}.npz'
    if not src.is_file():balanced(b5.nominal(i),dest=src)
    with np.load(src) as a:r=json.loads(str(a['result']))
    row=dict(seed=i,success=r['success'],fall=r['fall'],cruise=r['cruise'],sha=a5.sha(src))
    if r['success']:
        z=FINAL5/f'{i}.npy';np.save(z,b5.reference(src));row['ref']=a5.sha(z)
    return row
if __name__=='__main__':
    FINAL5.mkdir(exist_ok=True)
    a5.put(FINAL5/'cases.json',list(combined_cases()))
    with ProcessPoolExecutor(3) as ex:
        rows=[]
        for r in ex.map(prep,range(2521600,2521608)):
            print(r['seed'],r['success'],flush=True)
            rows.append(r);a5.put(FINAL5/'source.json',rows)
