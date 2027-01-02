from trial211 import *
def trialcase(c):
    path=OUT211/'test'/(fname(c)+'.json')
    if path.exists():return fname(c)
    p=tmpl(c['seed']);ref=np.load(OUT211/'data'/f"nominal_{c['seed']}.npy")
    dest=OUT211/'film'/f"{c['condition']}_P211.npz" if c['seed']==2521300 else None
    r=run211(c,p,dest=dest,ref=ref)
    if dest:run210(c,p,dest=OUT211/'film'/f"{c['condition']}_P210.npz")
    put(path,dict(case=c,result=r))
    return fname(c),r['action'],r['success'],round(r['peak'],2),round(float(r['impulse']),3)
if __name__=='__main__':batch(trialcase,list(schedule('test')),7,'test')
