"""Post-hoc continuation probe. Every case has 3.4+ s of commanded motion after the pulse."""
import validation as lab
from validation import *
EXTRA=RUN/'continuation'
def make():
    for j,dir_deg in enumerate((90.,-95.,148.,-36.,15.,-141.)):
        seed=9731500+j
        mu=float(np.random.default_rng(seed).uniform(.46,.765))
        s=motion(seed,[(318,.32,0.)],[(134+6*j,5.5+.65*j,dir_deg)],mu,25,104)
        assert s['b']-s['pulses'][0][0]>=5+130
        yield s
def one(job):
    lab.RUN=EXTRA
    r=lab.eval1(job)
    assert r['step_resumed'] is not None
    return r
def main(n=3):
    verify()
    for k,h in load(RUN/'lock.json').items():
        assert digest((RUN/'specs.json') if k=='specs' else D/k)==h
    (EXTRA/'traces').mkdir(parents=True,exist_ok=True)
    scenarios=list(make())
    write(EXTRA/'specs.json',scenarios)
    jobs=[(tag,'push',i,s) for i,s in enumerate(scenarios) for tag in TAGS]
    rows=[]
    with ProcessPoolExecutor(n) as pool:
        for row in pool.map(one,jobs):
            rows.append(row)
            if len(rows)%4==0:print(row['seed'],len(rows),[r['reason'] for r in rows[-4:]])
    write(EXTRA/'episodes.json',rows)
    for tag in TAGS:
        q=[r for r in rows if r['tag']==tag]
        print(tag,{k:sum(r[k] for r in q) for k in ('n','alive','precise','step_adjusted','step_resumed','overtime')})
if __name__=='__main__': main(int(sys.argv[1]) if len(sys.argv)>1 else 3)
