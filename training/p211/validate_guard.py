from guard211 import *
def holdout():
    for seed in range(2521400,2521408):
        g=np.random.default_rng(seed)
        for name,d,f in [('normal',(.7,1.5),(.6,2.)),('tight',(2.,3.5),(4.,7.)),('friction',(1.,2.),(14.,20.)),
                          ('damping',(6.,8.),(1.,3.)),('locked',(.8,1.5),(.6,1.8)),('overload',(20.,27.),(55.,70.)),
                          ('ood',(5.,6.5),(10.,13.5))]:
            yield dict(nominal(seed),split='guard',condition=name,locked=name=='locked',
                       damping=float(g.uniform(*d)),friction=float(g.uniform(*f)))
def prep(c):
    gen(c['seed']);return calc_ref(c)
def checkguard(c):
    p=OUT211/'guard'/(fname(c)+'.json')
    if p.exists():return fname(c)
    src=tmpl(c['seed']);ref=np.load(OUT211/'data'/f"nominal_{c['seed']}.npy")
    new=run211guard(c,src,ref=ref)
    # With zero correction the controls are identical, up to a diagnostic log event.
    if new['trim_mm']>0.:
        old=run211(c,src,ref=ref)
    else:old=dict(new,method='P211',events=[e for e in new['events'] if e['kind']!='load_trim'])
    put(p,dict(case=c,P211=old,guard=new,identical_action=not bool(new['trim_mm'])))
    return fname(c),new['trim_mm'],new['peak'],new['success']
if __name__=='__main__':
    tests=list(holdout())
    put(OUT211/'guard'/'protocol.json',tests)
    n=int(sys.argv[1]) if len(sys.argv)>1 else 6
    batch(prep,[c for c in tests if c['condition']=='normal'],n,'prep_guard')
    batch(checkguard,tests,n,'guard')
