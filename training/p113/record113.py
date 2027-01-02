"""Re-run each selected film case and verify all positions, velocities and motor targets."""
from freeze113 import *
def record(job):
    s,k,row=job
    path=E13/'traces'/f"{s['seed']}_{k}.npz"
    twin=None
    if row.get('twin_hash'):
        twin,_=run13(k,no_push(s))
        assert fingerprint(twin)==row['twin_hash']
    r,c=run13(k,s,path=path,twin=twin)
    with np.load(path,allow_pickle=False) as z:
        sha=hashlib.sha256(b''.join(z[t].tobytes() for t in ('qpos','qvel','ctrl'))).hexdigest()
        assert sha==row['hash'] and str(z['policy'])==k and len(z['time'])==row['n']+1
        assert np.isfinite(z['angmom']).all() and np.isfinite(z['load']).all()
        if k in ('p113','height'):
            assert np.isfinite(z['mpc_step']).all() and np.isfinite(z['wbc_norm']).all()
            assert z['wbc_norm'].max()>0. and z['dynamics_residual'].max()<1.e-7
        if k=='height':assert np.isfinite(z['height_m']).all()
        if twin is not None:np.testing.assert_array_equal(z['twin_feet'],twin.ft)
    return dict(path=path.name,policy=k,seed=s['seed'],sha256=digest(path),hash=sha)
def main():
    verify()
    (E13/'traces').mkdir(exist_ok=True)
    specs={s['seed']:s for g,k,s in load(E13/'specs.json')}
    table={(r['seed'],r['family']):r for r in load(E13/'episodes.json')+load(E13/'variants.json')}
    cases=load(H13/'film/shots.json')['cases']
    seeds=list(dict.fromkeys(c['seed'] for c in cases))
    opt={c['seed'] for c in cases if c.get('height')}
    items=[(i,k) for i in seeds for k in VERSIONS+(('height',) if i in opt else ())]
    work=[(specs[i],k,table[i,k]) for i,k in items]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 4) as pool:
        proof=list(pool.map(record,work))
    save(E13/'reproduction.json',proof)
    print('verified',len(proof),'tracks')
    for i in seeds:print(i,[table[i,k]['reason'] for j,k in items if j==i])
if __name__=='__main__':main()
