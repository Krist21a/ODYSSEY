"""The PREVIOUS assisted policy alone uses same-seed calibration. Isolated files, no access by P212."""
from samples212 import *
from guard211 import run211guard
OLD12=D12/'assisted';OLD12.mkdir(exist_ok=True)
def makeold(seed):
    p=OLD12/f'{seed}.npz';ref=OLD12/f'{seed}.npy'
    if not p.exists():legacy(nominal(seed),dest=p)
    if not ref.exists():np.save(ref,reference(p))
    return seed
def old211(c):
    p=OLD12/(key212(c)+'.json')
    if not p.exists():
        seed=c['seed']
        r=run211guard(c,OLD12/f'{seed}.npz',ref=np.load(OLD12/f'{seed}.npy'))
        put(p,dict(case=c,result=r))
    return p.name
if __name__=='__main__':
    jobs212(makeold,range(2532300,2532320),5,'assist_template')
    jobs212(old211,list(conditions('test')),3,'assist_run')
