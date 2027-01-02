from common110 import *
from tasks110 import panel
from concurrent.futures import ProcessPoolExecutor
from fit110 import quality
import landing110, preview110
from foot import redirect
def assess_trial(arg):
    name,z,s=arg
    test=[];now=time.perf_counter()
    if name in ['p18','p19']:r=run(name,s)
    elif name=='reactive':r=rollout(s,landing110.Controller,z)
    elif name=='foot':r=rollout(s,redirect.Controller,redirect.INIT)
    else:
        def make(p):
            c=preview110.Controller((z,name));test.append(c)
            return c
        r=rollout(s,make)
    elapsed=time.perf_counter()-now
    m=summarize(r)
    log=test[0].decisions if test else []
    return dict(m,name=name,decisions=log,elapsed=elapsed,score=quality(r)[0],hash=fingerprint(r))
def examine(label,workers,count,names,filename='best.npy'):
    z=np.load(OUT/'capture'/filename)
    samples=[s for _,s in panel(5410000,count)]
    if label=='smoke':
        samples=[old(2884501),old(4776113)]+samples[:1]
    save(OUT/label/'dev.json',samples)
    np.save(OUT/label/'coefficients.npy',z)
    with ProcessPoolExecutor(workers) as pool:
        for method in names:
            rows=list(pool.map(assess_trial,[(method,z,s) for s in samples]))
            save(OUT/label/(method+'.json'),rows)
            print(method,len(rows),np.round([sum(r[k] for r in rows) for k in ('alive','precise','done')],3),np.mean([r['score'] for r in rows]).round(3),flush=True)
            for x in rows:
                if x['alive'] and label!='smoke':continue
                print(x['seed'],x['reason'],round(x['error_cm'],1),round(x['peak_deg'],1),round(x['elapsed'],2),[(v[0],v[2],round(v[3][v[2]],2)) for v in x['decisions']],flush=True)
if __name__=='__main__':examine(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
