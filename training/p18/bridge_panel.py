"""Rank transition policies on held-back development scenarios, distinct from the main test."""
from bridge_fit import *
def challenge(seed,n):
    rng=np.random.default_rng(seed+347)
    for j in range(n):
        k=j%8
        sign=-1. if j%3 else 1.
        w=float(sign*rng.uniform(.18,.327))
        v=float(rng.uniform(.163,.236))
        f=float(rng.uniform(.252,.309))
        a=int(rng.integers(69,119));b=int(rng.integers(84,116))
        p=int(rng.integers(71,100))
        hits=[]
        if k==0:parts=[(a,v,w),(p,0.,0.),(b,v,-w)]
        if k==1:parts=[(a,v,0.),(b,f,w),(a,v,-w)]
        if k==2:parts=[(a,f,-w),(p,0.,0.),(a,v,0.),(p+2,0.,0.),(b,f,w)]
        if k==3:parts=[(a,v,w),(b,v,-w),(a,v,0.)]
        if k==4:parts=[(a,v,0.),(p,0.,0.),(b,f,w)]
        if k==5:parts=[(a,v,w),(b,v,0.)]
        if k==6:parts=[(a+b,f,0.)]
        if k==7:parts=[(a,v,0.),(b,f,-w)]
        end=25+sum(z[0] for z in parts)
        if k==4:hits=[(25+a+int(rng.integers(-5,8)),rng.uniform(3.,7.8),rng.uniform(-180.,180.))]
        if k==5:hits=[(int(rng.integers(50,end-45)),rng.uniform(4.6,8.9),rng.uniform(-180.,180.))]
        if k==7:hits=[(end+int(rng.integers(-7,9)),rng.uniform(3.1,7.98),rng.uniform(-180.,180.))]
        yield motion(seed+j,parts,hits,rng.uniform(.41,.81),25,int(rng.integers(90,106)))

def candidates(source):
    root=WORK/source
    best=np.load(root/'best.npy')
    allchecks=sorted(root.glob('check_*.npz'))
    viable=[]
    for f in allchecks:
        with np.load(f) as z:
            for r,p in zip(z['results'],z['candidate']):
                m=summary(r)
                if m['precise']==len(r):
                    # Balance launch, approach, post-stop quiet, foot impacts and arm motion.
                    score=(m['quick']/500+m['jerk']/330+m['rest']/45+m['leg']/560+
                           m['arm']/85+m['waist']/140+m['cmdacc']/12)
                    if not np.allclose(p,best):viable.append((score,p.copy()))
    smooth=sorted(viable,key=lambda pair:pair[0])[0][1] if viable else START.copy()
    tilted=best.copy()
    # Only two fixed neighboring candidates, not a fit on the main test.
    tilted[0:4]=[.634,.737,.437,.31];tilted[4:8]=[1.48,1.39,1.19,.82]
    tilted[8:12]=[.15,.055,.095,.058]
    tilted[12]=.020
    mild=best.copy()
    mild[0:4]=[.728,.770,.494,.335];mild[4:8]=[1.69,1.53,1.29,.78]
    mild[8:12]=[.13,.080,.090,.067]
    mild[12:15]*=.50
    return dict(guard=None,best=best,smooth=smooth,tilted=tilted,mild=mild)

def rank(result,control):
    n=len(control)
    # Paired medians suppress the impact of rare contact peaks on the smoothing comparison.
    alive=result[:,2].sum()/n
    hold=result[:,3].sum()/n
    strict=result[:,4].sum()/n
    paired=(control[:,3]*result[:,3])>.5
    if not paired.any():return -1.
    ratios=np.median(result[paired,8:15]/np.maximum(1.,control[paired,8:15]),axis=0)
    weighted=np.array([.18,.10,.22,.16,.17,.066,.104])@np.clip(ratios,.35,1.6)
    return float(1.0*alive+1.5*hold+1.6*strict+1.05*(1.-weighted)-
                 .08*np.median(result[paired,5])-.06*np.median(result[paired,6]))
def main(a):
    dest=WORK/a.output
    dest.mkdir(parents=True,exist_ok=False)
    batch=list(challenge(a.seed,a.count))
    choices=candidates(a.origin)
    (dest/'specs.json').write_text(json.dumps(dict(args=vars(a),batch=batch,keys=KEYS,
              candidates={k:None if p is None else p.tolist() for k,p in choices.items()}),indent=1))
    log={};raw=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,(name,p) in enumerate(choices.items()):
            data,k=get(pool,[p],batch)
            raw.append(data[0])
            info=summary(data[0]);info['ranking']=rank(data[0],raw[0])
            log[name]=info
            print(name,info,flush=True)
    sel=max((x for x in choices if x!='guard'),key=lambda x:log[x]['ranking'])
    np.save(dest/'results.npy',np.stack(raw))
    np.save(dest/'best.npy',choices[sel])
    (dest/'report.json').write_text(json.dumps(dict(summary=log,selected=sel,total_steps=sum(r['n'] for r in log.values())),indent=1))
    print('selection',sel,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('output')
    a.add_argument('--origin',default='soft1')
    a.add_argument('--count',type=int,default=24)
    a.add_argument('--seed',type=int,default=2151000)
    main(a.parse_args())
