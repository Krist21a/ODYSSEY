"""Publish scene choices only after all training and paired scoring. Hash-verify each trajectory."""
from evaluate112 import CACHE
from select112 import *
from range112 import DIR,Ranging
import shutil
def record(job):
    base,s,k,row=job
    path=base/'traces'/f"{s['seed']}_{k}.npz"
    if k=='p110' and (CACHE/path.name).is_file():
        shutil.copyfile(CACHE/path.name,path)
    elif k=='range':
        with ground(s) as g:
            c=Ranging(new_policy('p112'),g.model,g.data)
            src=CommandSource(c,s);dist=[];correction=[]
            sensor=c.read
            def sample(origin):
                scan=sensor(origin);dist.append(scan);return scan
            c.read=sample
            act=c.act
            def joint(*args):
                a=act(*args);correction.append(c.offset.copy());return a
            c.act=joint
            r=rollout(s,Factory(src),None,path)
        with np.load(path,allow_pickle=False) as z:t={k:z[k] for k in z.files if k!='policy'}
        np.savez_compressed(path,**t,angmom=momentum_trace(r),policy='range',distance_m=dist,servo_correction=correction)
    else:
        r,_=episode(k,s,path=path)
    with np.load(path,allow_pickle=False) as z:
        sha=hashlib.sha256(b''.join(z[t].tobytes() for t in ('qpos','qvel','ctrl'))).hexdigest()
        assert sha==row['hash'] and str(z['policy'])==k and len(z['time'])==row['n']+1
        assert np.isfinite(z['angmom']).all() and np.isfinite(z['load']).all()
    return dict(path=path.name,policy=k,seed=s['seed'],sha256=digest(path),hash=sha)
def main():
    seal()
    extra='--range' in sys.argv
    film=HERE12/'film';base=E12;names=FAMS
    if extra:
        base=DIR;film=film/'range';names=('p111','p112','range')
    (base/'traces').mkdir(exist_ok=True)
    specs={row[-1]['seed']:row[-1] for row in load(base/'specs.json')}
    table={(r['seed'],r['family']):r for r in load(base/'episodes.json')}
    seeds=list(dict.fromkeys(s['seed'] for s in load(film/'shots.json')['cases']))
    work=[(base,specs[i],k,table[i,k]) for i in seeds for k in names]
    with ProcessPoolExecutor(3) as pool:proof=list(pool.map(record,work))
    save(base/'reproduction.json',proof)
    print('verified',len(proof),'tracks')
    for i in seeds:print(i,[table[i,k]['reason'] for k in names])
if __name__=='__main__':main()
