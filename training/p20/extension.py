"""Extra deployment stress tests with the exploratory gait, separate from locked primary evaluation."""
import session
from learn import *
from p115.advance import Controller as Extra
from assess import summarize
import argparse
BASE=RUN/'extra'
def extra_controller(name,m,d):
    return Extra() if name=='advance' else control(name,m,d)
def test(job):
    s,v=job
    session.control=extra_controller
    name=f"{s['seed']}_{round(v*1000)}.npz"
    dest=BASE/'traces'/name
    r=session.episode(s,'advance',v,frozen(),dest)
    return dict(**r,policy='advance_'+str(int(v*1000)),filename=name,sha256=sha(dest))
if __name__=='__main__':
    specs=read(RUN/'cases.json')
    BASE.mkdir(exist_ok=True,parents=True)
    put(BASE/'protocol.json',dict(note='Separate transfer test. Frozen contact residual with exploratory gait. No retuning.',speeds=[SPEED,.45],cases=specs['test'],
        advance={str(p.relative_to(T)):sha(p) for p in [T/'p115/pace.py',T/'p115/advance.py',T/'p115/run/advance_winner.npz']},original=sources()))
    data=[]
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(test,[(s,v) for v in (SPEED,.45) for s in specs['test']]):
            data.append(r)
            if not r['success']:brief(r)
            put(BASE/'results.json',data)
    report=summarize(data)
    put(BASE/'summary.json',report)
    print([(k,r['success'],r['fall'],r['duration'],r['position_error']) for k,r in report.items()])
