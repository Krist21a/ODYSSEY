from controller113 import *
def test(seed):
    s=next(s for g,s in development() if s['seed']==seed)
    c=Controller(trace=True)
    with ground(s):r=rollout(s,Factory(CommandSource(c,s)),None)
    p=summarize(r)
    w=c.servo
    print(seed,r.n,p['reason'],p['error_cm'],w.solves,w.calls,w.largest,np.linalg.norm(np.array([a[1] for a in w.log]),axis=1).max(),w.wbc.err,flush=True)
    assert np.linalg.eigvalsh(w.wbc.M).min()>0 and w.wbc.err<1.e-7
if __name__=='__main__':
    for i in [8953000,8963001,8973004,8983011]:test(i)
