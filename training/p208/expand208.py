"""Refine momentum control and the CMU arm lead with paired development starts."""
from select208 import *
def population(n=12):
    rng=np.random.default_rng(208431)
    specs={}
    for i in range(96):
        # Explore slower cycles compensated with swing velocity and phase feedback.
        delta=np.zeros(14)
        delta[[0,1,2,3,4,5,7,9,10,11,12,13]]=rng.uniform(
            [.0,-1.,-.08,.0,-.12,-.08,-.24,-.16,-1.2,-1.,-1.,-.3],
            [1.05,.10,.10,.36,.12,.16,.12,.16,.3,1.5,1.,1.15])
        specs['e%03d'%i]=dict(epoch=[36,16,4][i%3],coeff=[1.,.65][i%2],gain=rng.uniform(.3,.83),arm=rng.uniform(.09,.44),delta=delta.tolist())
    # Evaluate on both mirrored starts. Expand to 8–12m only for the survivors.
    with ProcessPoolExecutor(n) as pool:
        allrows=[]
        for name,count,ds in [('rough',2,[4.]),('route',10,[4.,6.,8.]),('distance',12,[12.])]:
            for tag,spec in specs.items():publish(tag,**spec)
            cs=[case(2182510+20*len(allrows)+j,.405,ds[j%len(ds)]) for j in range(count)]
            jobs=[(tag,c,False) for tag in specs for c in cs]
            results=list(pool.map(task,jobs))
            out=[]
            for i,(tag,spec) in enumerate(specs.items()):
                a=results[i*count:(i+1)*count];m=summary(a)
                g=grade(m)+10*min(m['gap'],.233)-9*abs(m['cruise']-.415)-.005*abs(m['spm']-111)+1.5*m['score_style']
                out.append(dict(tag=tag,spec=spec,grade=g,**m,records=a))
            out.sort(key=lambda row:-row['grade']);put(O/(name+'.json'),out);allrows.append(out)
            for row in out[:6]:print(name,row['tag'],*[round(float(row[k]),4) for k in ['success','strict','fall','gap','spm','cruise','score_style','terminal_sway','grade']],flush=True)
            specs={r['tag']:r['spec'] for r in out[:(16 if count==2 else 5)]}
if __name__=='__main__':population(int(sys.argv[1]))
