"""Playback through the manual command queue, no GUI and no access to the preset commands."""
from live111 import demo
from core111 import *
import io
from contextlib import redirect_stdout
from eval111 import seal

def case(job):
    f,key,tick=job
    with redirect_stdout(io.StringIO()):
        v=demo(6812253,False,False,False,True,f,key,tick)
    pre=[(t,k) for t,k in v['selections'] if t<=tick+1]
    assert not pre
    v.update(tick=tick,key=key)
    return v

if __name__=='__main__':
    seal()
    jobs=[(0.,'J',121)]+[(f,key,tick) for f in (4.5,6.) for key in 'IJKL' for tick in (101,111,121,131,141)]
    with ProcessPoolExecutor(5) as pool:rows=list(pool.map(case,jobs))
    for f in (0.,4.5,6.):
        subset=[x for x in rows if x['impulse_ns']==f]
        print('keyboard',f,len(subset),'survived',sum(not v['fall'] for v in subset),'low end speed',sum(not v['fall'] and v['end_speed']<=.08 for v in subset))
        print([(v['tick'],v['key'],v['steps']) for v in subset if v['fall']])
    save(R/'keyboard.json',rows)
    # Pace one successful and one failed example in a single process.
    v=[demo(6812253,False,False,True,True,f) for f in (4.5,6.)]
    for x in v:
        ref=next(r for r in rows if r['impulse_ns']==x['impulse_ns'] and r['key']=='J' and r['tick']==121)
        assert all(x[k]==ref[k] for k in ('fall','steps','final_xy','end_speed','selections'))
    save(R/'keyboard_paced.json',v)
