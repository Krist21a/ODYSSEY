"""Exploratory pre-contact speed shaping. Separate from frozen selection and the movie."""
from learn import *
import p20.arm.servo as servo
P=RUN/'probe'
class Probe(servo.Arm):
    def trajectory(self):
        t=self.age;phase=self.phase
        goal=super().trajectory()
        # Slow the path clock smoothly over the first-contact interval. Do not query
        # the lock, resistance, future force, test seed or any model parameters.
        if phase==self.phase=='lever':
            ramp=servo.slow((t-.25)/.18)*servo.slow((.86-t)/.18)
            passed=servo.slow((self.monitor.lever-.022)/.065)
            self.age=t+(self.age-t)*(1.-.71*ramp*(1.-passed))
        return goal
def one(job):
    case,variant=job
    old=servo.Arm
    if variant=='probe':servo.Arm=Probe
    dest=P/'traces'/f"{case['seed']}_{int(case['locked'])}_{variant}.npz"
    try:r=episode(case,'p115',SPEED,frozen(),dest,limit=15.)
    finally:servo.Arm=old
    return dict(**r,locked=case['locked'],variant=variant,trace=dest.name,sha=sha(dest))
def evaluate(quick):
    spec=read(RUN/'cases.json')
    jobs=[]
    if quick:
        for c in spec['tune'][:2]:
            for locked in (True,False):
                jobs.append(({**c,'locked':locked},'probe'))
    else:
        for c in spec['test']:
            for k in ['frozen','probe']:jobs.append(({**c,'locked':True},k))
            jobs.append((c,'probe'))
        for c in spec['hard']:jobs.append((c,'probe'))
        put(P/'spec.json',dict(jobs=jobs,source=sha(Path(__file__)),controller=sha(D/'frozen.npz'),selection='exploratory after locked seed 2016010; no reselection'))
    rows=[]
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(one,jobs):
            rows.append(r)
            if quick or r['power']==r['locked'] or r['fall']:brief(r)
            if len(rows)%9==0:print(len(rows),flush=True)
    table={}
    for g,locked,k in sorted(set((r['group'],r['locked'],r['variant']) for r in rows)):
        data=[r for r in rows if (r['group'],r['locked'],r['variant'])==(g,locked,k)]
        label=f"{g}_{'locked' if locked else 'free'}_{k}"
        table[label]={a:sum(int(r[a]) for r in data) for a in ('success','power','cleared','stable','fall','arrival','touched')}
        table[label].update(n=len(data))
        for a in ('duration','lever_peak_N','door_peak_N','max_depth_mm','contact_impulse_Ns'):
            values=[r[a] for r in data]
            table[label][a]=[min(values),float(np.median(values)),max(values)]
        print(label,table[label],flush=True)
    put(P/('dev.json' if quick else 'results.json'),dict(table=table,rows=rows))
if __name__=='__main__':evaluate('--quick' in sys.argv)
