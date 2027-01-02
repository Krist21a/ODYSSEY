import sys,platform,os
from pathlib import Path
W4=Path(__file__).resolve().parent
sys.path.insert(0,str(W4.parent/'p203'))
from release203 import *
R4=W4/'run'
def check():
    out=dict(python=platform.python_version(),system=platform.platform(),numpy=np.__version__,mujoco=mj.__version__,controller=signature(),weight=sha(Z/'frozen.npz'),runs=[])
    for source in [Z/'movie.npz',Z/'test/traces/2017011_P203.npz']:
        with np.load(source) as a:c=json.loads(str(a['scenario']));ref=json.loads(str(a['result']))
        r=run203(c,policy(),tail=ref['tail'])
        assert r['hash']==ref['hash']
        out['runs'].append(r)
        put(R4/'startup.json',out)
        print(r['seed'],r['hash'],r['success'],r['power_on'],r['locked'] if 'locked' in r else c['locked'],r['duration'],r['elapsed'],flush=True)
if __name__=='__main__':check()
