from eval207 import *
import csv
def runpair(c):
    path=R/'old_pair'/f"{c['seed']}_Mild.npz"
    r=deterministic(c,'match0',path)
    return path
if __name__=='__main__':
    cases=[c for c in data(R/'baseline_cases.json') if c['request']==.405]
    with ProcessPoolExecutor(6) as ex:paths=list(ex.map(runpair,cases))
    from extra_audit import runcheck
    from p207.audit.evaluate import paired,summarize
    with ProcessPoolExecutor(6) as ex:alt=list(ex.map(runcheck,paths))
    base=[]
    with (D/'audit/release/cases.csv').open(encoding='utf-8-sig') as f:
        items={int(z['seed']):z for z in csv.DictReader(f) if z['tag']=='P206'}
    for row in alt:
        z=items[row['seed']];ref={}
        assert z['reset_sha256']==row['reset_sha256']
        for k,v in z.items():
            if v in ('True','False'):ref[k]=v=='True'
            elif v:
                try:ref[k]=float(v)
                except ValueError:ref[k]=v
            else:ref[k]=None
        base.append(ref)
    put(D/'extra'/'old_vs_mild.json',dict(old=summarize(base),mild=summarize(alt),paired=paired(base,alt),episodes=alt))
    for b in (base,alt):
        print(len(b),sum(r['goal_once_and_stable'] for r in b),sum(r['goal_at_end_and_stable'] for r in b),[np.median([r[k] for r in b]) for k in ['cruise_mps','step_cm','cadence_spm','slip_mm_m']])
