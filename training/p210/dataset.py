from sim210 import *
def cases(group):
    n,seed={'train':(10,2510100),'dev':(4,2510200),'test':(20,2510300)}[group]
    for j in range(n):
        gen=np.random.default_rng(seed+j)
        # Physically distinct resistance ranges. OOD is withheld from MLP fitting.
        for label,dr,fr in [
            ('normal',(.7,1.5),(.6,2.0)),('tight',(2.,3.5),(4.,7.)),
            ('friction',(1.,2.),(14.,20.)),('damping',(6.,8.),(1.,3.)),
            ('locked',(.8,1.5),(.6,1.8)),('overload',(20.,27.),(55.,70.)),
            ('ood',(5.,6.5),(10.,13.5))]:
            if group!='test' and label=='ood':continue
            yield dict(nominal(seed+j),split=group,condition=label,locked=label=='locked',damping=float(gen.uniform(*dr)),friction=float(gen.uniform(*fr)))
def features(s):
    return np.array([np.r_[x,f] for t,x,f in s.features])
def probes(c):
    p=R/'data'/f"{c['seed']}_{c['condition']}.npz"
    if p.exists():return p.name
    root=Sim(c,template(c['seed']))
    a=root.fork();a.inspect(45,.2)
    fixed=a.fork();fixed.inspect(6,.2)
    fast=a.fork();fast.inspect(6,.40)
    passive=root.fork();passive.inspect(31,.33)
    data=dict(early=features(a),fixed=features(fixed),fast=features(fast),passive=features(passive),
        case=json.dumps(c),start=a.start,peak=[z.mon.peak_l for z in (a,fixed,fast,passive)],
        angle=[max(k[3] for k in z.sub) for z in (a,fixed,fast,passive)])
    assert max(data['angle'])<.262
    np.savez_compressed(p,**data)
    return p.name
if __name__=='__main__':
    (R/'data').mkdir(exist_ok=True)
    split={k:list(cases(k)) for k in ['train','dev','test']}
    put(R/'split.json',split)
    with ProcessPoolExecutor(5) as ex:
        for i,x in enumerate(ex.map(probes,split['train']+split['dev'])):
            if i%6==5:
                print(i+1,x,flush=True)
                with open(R/'data.log','a') as f:print(i+1,x,file=f)
