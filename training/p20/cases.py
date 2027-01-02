"""Deterministic independent splits for FIRST LIGHT. All distances in m, angles in radians, time in seconds."""
from walk20 import *
def scenario(seed,group='train',**updates):
    rng=np.random.default_rng(seed)
    d=dict(seed=seed,group=group,dist=float(rng.uniform(2.04,2.31)),side=float(rng.uniform(-.047,.047)),
           mu=float(rng.uniform(.455,.783)),resistance=float(rng.uniform(.75,1.35)),g=9.81,locked=False,mode='work')
    d.update(updates);return d
def suite():
    return {'train':[scenario(2015010+i) for i in range(8)],
            'tune':[scenario(2015110+i,'tune') for i in range(6)],
            'test':[scenario(2016010+i,'test') for i in range(16)],
            'hard':[scenario(2016210+i,'hard',resistance=r,side=y,mu=.48) for i,(r,y) in enumerate([
                (1.65,-.07),(1.95,.08),(2.35,-.05),(2.85,.015),(3.5,-.015),(4.2,.045)])],
            'negative':[scenario(2017010+i,'negative',mode=tag,locked=(tag=='locked')) for i,tag in enumerate(('idle','locked','abort','near'))],
            'low_g':[scenario(2018010+i,'low_g',g=4.) for i in range(4)]}
if __name__=='__main__':
    out=RUN/'cases.json'
    if out.exists():assert read(out)==suite()
    else:put(out,suite())
    print('Scenario groups',[(k,len(v)) for k,v in suite().items()],sha(out))
