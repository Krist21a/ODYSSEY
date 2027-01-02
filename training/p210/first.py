from pathlib import Path
import sys,os
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'p203'))
from release203 import *
if __name__=='__main__':
    c=case_list()[-1].copy()
    print(c)
    for lock in (False,True):
        c['locked']=lock
        d=Path(os.environ.get('ODY_210_RUN',here/'run'))/('lock.npz' if lock else 'normal.npz')
        r=run203(c,policy(),dest=d)
        print(r['success'],r['stable'],r['cleared'],r['elapsed'],r['lever_peak_N'],r['duration'],r['lever_contact'],r['power_on'])
        a=np.load(d)
        print([(a['time'][i],x) for i,x in enumerate(a['phase']) if not i or x!=a['phase'][i-1]])
        put(d.with_suffix('.json'),r)
