"""Independent level-walk extension. A three-controller replay on the first hold-out route."""
from freeze113 import *
from weight13.transfer import Controller as Transfer
def main():
    verify()
    folder=H13/'film/transfer'
    (folder/'traces').mkdir(parents=True,exist_ok=True)
    seed=9760000
    s=motion(seed,[(271,.22,0.)],mu=float(np.random.default_rng(seed).uniform(.452,.778)),start=25,stop=95)
    rows=[]
    for name in ('p112','p113','transfer'):
        path=folder/'traces'/f'{seed}_{name}.npz'
        if name=='transfer':
            c=Transfer()
            with ground(s) as g:r=rollout(s,Factory(CommandSource(c,s)),None,path)
            with np.load(path,allow_pickle=False) as z:out={k:z[k] for k in z.files if k!='policy'}
            np.savez_compressed(path,**out,angmom=momentum_trace(r),policy=name)
        else:r,c=run13(name,s,path=path)
        row=dict(summarize(r),hash=fingerprint(r),suite='walk',family=name,plans=len(c.decisions),slope=0.)
        print(s,name,row['reason'],row['hash'],flush=True)
        rows.append(row)
    save(folder/'episodes.json',rows)
    save(folder/'specs.json',[['walk','walk',s]])
if __name__=='__main__':main()
