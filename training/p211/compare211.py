from trial211 import *
def noforce(c):
    d=OUT211/'noforce'/(fname(c)+'.json')
    if not d.exists():
        t=tmpl(c['seed']);ref=np.load(OUT211/'data'/f"nominal_{c['seed']}.npy")
        r=run211(c,t,ref=ref,reflex=False)
        put(d,dict(case=c,result=r))
    return fname(c)
if __name__=='__main__':
    (OUT211/'noforce').mkdir(exist_ok=True)
    batch(noforce,list(schedule('test')),7,'noforce')
