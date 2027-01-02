from task213 import *
FAMILIES=[(2522600,'P205'),(2522600,'P206'),(2522602,'P206'),(2522606,'P206'),(2522601,'P206')]
def vars13(i,g,split):
    gen=np.random.default_rng(i+int(g[-1]))
    for label,b,f in [('normal',(.7,1.5),(.6,2.)),('tight',(2.,3.5),(4.,7.)),('friction',(1.,2.),(14.,20.)),
                     ('damping',(6.,8.),(1.,3.)),('locked',(.8,1.5),(.6,1.8)),('overload',(20.,27.),(55.,70.)),('ood',(5.,6.5),(10.,13.5))]:
        if split=='train' and label=='ood':continue
        yield dict(nominal(i),split=split,gait=g,condition=label,locked=label=='locked',damping=float(gen.uniform(*b)),friction=float(gen.uniform(*f)))
def id13(c):return str(c['seed'])+'_'+c['gait']+'_'+c['condition']
def capture13(c):
    p=W13/'train'/(id13(c)+'.npz')
    if not p.exists():
        a=Trial13(c,pre13(c['seed'],c['gait']))
        for j in range(154):a.drive(1. if j<16 else .14)
        for j in range(27):a.drive(.74,.003*servo.slow(j/20),'press')
        f=np.array(a.sub[-len(a.raw):])[:,1]
        np.savez_compressed(p,x=a.raw,y=f,c=json.dumps(c))
    z=np.load(p);f=z['y'][:1540]
    return id13(c),round(float(f.max()),3),round(float(f.sum()*.002),3),int(np.argmax(f>.1))
if __name__=='__main__':jobs13(capture13,[c for i,g in FAMILIES for c in vars13(i,g,'train')],'collect')
