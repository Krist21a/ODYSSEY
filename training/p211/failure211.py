from trial211 import *
def savepair(key,name):
    c=read(OUT211/'test'/(key+'.json'))['case'];p=tmpl(c['seed'])
    for m in ('P211','P210'):
        d=OUT211/'film'/f'{name}_{m}.npz'
        if m=='P211':r=run211(c,p,dest=d,ref=np.load(OUT211/'data'/f"nominal_{c['seed']}.npy"))
        else:r=run210(c,p,dest=d)
        print(key,m,r['action'],r['success'],r['peak'],r['impulse'],flush=True)
if __name__=='__main__':savepair('2521310_normal','failure')
