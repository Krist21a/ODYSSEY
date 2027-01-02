import os,sys
from pathlib import Path
D6=Path(__file__).resolve().parent
sys.path.insert(0,str(D6.parent/'p205'))
from balance205 import *
R6=D6/'run'
def file6(c,n):return R6/'traces'/f"{c['seed']}_{n}.npz"
def basejob(i):
    c=scenario(i,'regular');path=file6(c,'P205')
    if path.exists():return json.loads(str(np.load(path)['result']))
    return balanced(c,dest=path)
if __name__=='__main__':
    cfg=dict(train=[2161000,2162999],dev=[2163100,2163199],stop=[2160200,2160211],test=[2166100,2166199],long=[2167100,2167199],cross=[2522600,2522607],paired=16,seeds=[61601,61602,61603],upstream={str(f.relative_to(T)):sha(f) for f in [R5/'frozen.npz',ROOT5/'control205.py',ROOT5/'balance205.py',T/'p211/cross/taper.py',T/'p115/run/teacher.npz']})
    put(R6/'protocol.json',cfg)
    ref=R5/'support/2158100_support.npz'
    if ref.exists():
        a=np.load(ref);c=json.loads(str(a['scenario']));r=balanced(c)
        print('P205',r['seed'],r['success'],r['hash'],r['hash']==json.loads(str(a['result']))['hash'],flush=True)
    with ProcessPoolExecutor(4) as ex:
        rows=[]
        for r in ex.map(basejob,range(2166100,2166116)):
            rows.append(r);put(R6/'prior.json',rows);print(r['seed'],r['success'],r['cruise'],r['steps'],flush=True)
