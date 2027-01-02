"""Retain actual failures and rerun unchanged P116 interlock tests."""
from trial211 import *
from p116.bench import run as bench_run
def main():
    cases={}
    for key in ('2521316_ood','2521316_locked'):
        c=read(OUT211/'test'/f"{key}.json")['case'];p=tmpl(c['seed'])
        f=np.load(OUT211/'data'/f"nominal_{c['seed']}.npy")
        for method in ('P211','no_force') if key.endswith('locked') else ('P211','P210'):
            d=OUT211/'film'/f'{key}_{method}.npz'
            if method=='P210':r=run210(c,p,dest=d)
            else:r=run211(c,p,dest=d,ref=f,reflex=method=='P211')
            cases[key+'_'+method]=r
            print(key,method,r['success'],r['peak'],r['fall'],flush=True)
    for name in ('none','miss','abort','lever_only','weak','locked'):
        r=bench_run(name,locked=name=='locked')
        assert not r['power'];cases[name]=r
    put(OUT211/'negatives.json',cases)
if __name__=='__main__':main()
