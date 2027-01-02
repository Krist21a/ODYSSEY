from pathlib import Path
import sys,time
D207=Path(__file__).resolve().parent
sys.path.insert(0,str(D207.parent/'p206'))
from endurance import *
def teacher(job):
    i,v,d=job
    c=dict(flatcase(i,d,v),period=.46 if v<=.39 else .464 if v<.42 else .466)
    path=D207/'rolls'/f'{i}.npz'
    if not path.exists():
        main.Rolling=Local
        run206(c,dest=path)
    r=json.loads(str(np.load(path)['result']))
    return dict(seed=i,v=v,d=d,success=r['success'],fall=r['fall'],travel=r['travel'],ticks=r['steps'],elapsed=r['elapsed'],hash=r['hash'])
if __name__=='__main__':
    (D207/'rolls').mkdir(exist_ok=True)
    jobs=[(2170000+i,[.405,.38,.405,.38,.426,.405,.38,.405][(i//2)%8],[4.,3.2,5.,4.,4.,6.][(i//4)%6]) for i in range(64)]
    with ProcessPoolExecutor(9) as ex:
        rows=[]
        for r in ex.map(teacher,jobs):
            rows.append(r);put(D207/'run/teacher.json',rows)
            if len(rows)%8==1:print(len(rows),r,flush=True)
