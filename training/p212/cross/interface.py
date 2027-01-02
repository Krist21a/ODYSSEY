"""Extra transfer control: keep P212's independently trained motor schedule unchanged.
Switch to the shared schedule exactly when each locomotor yields control. No state reset."""
from combine import *
from p212.trial212 import FIXED
joint=X/'aligned'
def transfer(job):
    g,c=job;i=c['seed'];prefix=path6(i,g,'prefix')
    dest=joint/f"{i}_{g}_{c['condition']}.json"
    if dest.exists():return read(dest)
    # k commands from gait. Template lift starts at index k+1.
    k=len(np.load(prefix)['ctrl'])-2
    template=joint/f"schedule_{k}_{g}_{i}_{c['condition']}.npz"
    if not template.exists():
        a=np.load(FIXED);idx=int(np.flatnonzero(a['phase']=='lift')[0])
        new={}
        for name in ['phase','ctrl','qpos']:
            u=a[name];new[name]=np.concatenate([np.repeat(u[:1],k+1,axis=0),u[idx:]])
        tmp=joint/f"tmp_{g}_{i}_{c['condition']}.npz";np.savez(tmp,**new);tmp.replace(template)
    r=run212(c,template,method='active',prefix=prefix,dest=dest.with_suffix('.npz') if i==2522600 else None)
    put(dest,dict(gait=g,case=c,P212=r,source=sha(FIXED),prefix=sha(prefix),k=k))
    return read(dest)
if __name__=='__main__':
    joint.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as ex:
        for g in ['P205','P206']:
            a=list(ex.map(transfer,[(g,c) for c in cases()]))
            print(g,len(a),sum(r['P212']['success'] for r in a),sum(r['P212']['fall'] for r in a),flush=True)
