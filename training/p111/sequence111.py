"""Secondary endurance test with 3 distinct perturbations per trajectory and one commanded pause.
Not used for selection. Assign falls to the whole sequence even if they preclude later stimuli.
"""
from core111 import *
from eval111 import seal,single
from release111 import episode
from collections import Counter
BASE=R/'sequence'
def bank():
    for j in range(24):
        seed=6968100+j
        rng=np.random.default_rng(seed+441)
        sign=1. if j%2 else -1.
        w=float(rng.uniform(.15,.222))*sign
        seq=[(134,.208,w),(123,.237,0.),(88,0.,0.),(158,.211,-w),(77,.194,0.)]
        phi=sign*float(rng.uniform(65,116))
        directions=[phi,float(rng.uniform(-180,180)),-phi+float(rng.uniform(-30,30))]
        pulses=[[t+int(rng.integers(-9,10)),float(rng.uniform(3.85,7.35)),a] for t,a in zip((83,215,470),directions)]
        s=motion(seed,seq,pulses,float(rng.uniform(.42,.81)),27,110)
        s['cues']=[[29,65,7],[65,145,3],[145,199,1],[199,278,6],[278,363,7],[363,433,2],[433,524,4],[524,618,5]]
        yield s
def run_one(job):
    s,name=job
    r,c=single(s,name)
    row=dict(summarize(r),seed=s['seed'],family=name,hash=fingerprint(r))
    row['choices']=[[j,c.menu[k][0]] for j,age,k,_ in getattr(c,'decisions',[])]
    row['exposures']=sum(r.n>=t+5 for t,_,_ in s['pulses'])
    row['residual']=[]
    for t,_,_ in s['pulses']:
        if r.n<t+68:continue
        delta=r.q[t+46:t+69,19:]-STAND[12:]-r.human[t+46:t+69]
        row['residual'].append(float(np.rad2deg(np.sqrt(np.mean(delta**2)))))
    return row
def main():
    seal()
    specs=list(bank())
    previous={s['seed'] for g,c,s in load(DEST/'specs.json')}
    assert all(s['seed'] not in previous for s in specs)
    BASE.mkdir(parents=True,exist_ok=True)
    save(BASE/'specs.json',specs)
    save(BASE/'design.json',dict(controller=digest(R/'final.npz'),student=digest(R/'student.npz'),scenario=digest(BASE/'specs.json'),script=digest(Path(__file__))))
    names=(*NAMES,'no_arms')
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        rows=list(pool.map(run_one,[(s,k) for s in specs for k in names]))
    save(BASE/'episodes.json',rows)
    for k in names:
        sel=[r for r in rows if r['family']==k]
        print(k,len(sel),[sum(r[f] for r in sel) for f in ('alive','done','precise','exposures')],Counter(r['reason'] for r in sel))
    for i in range(0,len(rows),4):print(rows[i]['seed'],*[r['reason'] for r in rows[i:i+4]])
if __name__=='__main__':main()
