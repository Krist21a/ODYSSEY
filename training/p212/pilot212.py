from pathlib import Path
import os,sys
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'p211')]
from trial211 import *
D12=Path(os.environ.get('ODY_212_RUN',str(Path(__file__).resolve().parent/'run')))
D12.mkdir(exist_ok=True,parents=True)
FIXED=OUT211/'template/2521100.npz'
def probe212(j):
    c=nominal(j);m,d,mon,feet,x,y=config(c)
    with np.load(FIXED) as z:u=z['ctrl'];q=z['qpos']
    diffs=[]
    for i in range(1,len(u)):
        d.ctrl[:]=u[i]
        if i<360:mj.mj_step(m,d,nstep=10)
        else:
            for _ in range(10):mj.mj_step(m,d);mon.step(d)
        mj.mj_fwdPosition(m,d)
        if i in (100,250,340,410,540,570):diffs.append(np.round(d.qpos[:3]-q[i,:3],4).tolist())
        if fall(d.qpos):break
    return j,i,mon.opened,mon.power,round(mon.peak_l,3),diffs
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        for x in ex.map(probe212,range(2532000,2532008)):
            print(x,flush=True)
            with (D12/'pilot.log').open('a') as f:print(x,file=f)
