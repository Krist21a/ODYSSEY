from trial import *
def failure():
    c=read(R/'test/2510300_locked.json')['case']
    p=R/'film/failed_passive.npz'
    r=legacy(c,'P203',p)
    a=dict(np.load(p))
    np.savez_compressed(p,**a,decision_t=float(r['lever_contact']),action='guard',prob=np.nan)
    run210(c,template(c['seed']),'active',R/'film/failed_active.npz')
    print('legacy P203 locked vs active',flush=True)
if __name__=='__main__':failure()
