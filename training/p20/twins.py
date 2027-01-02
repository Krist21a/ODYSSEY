"""Counterfactual. Replay the very same task as the short with a blocked hinge."""
from learn import *
from arm.audit import audit
P=HERE/'twins';A=HERE/'film/take.npz';B=P/'blocked.npz'
if __name__=='__main__':
    cfg=read(HERE/'film/take.json')
    assert sha(A)==cfg['source_sha256']
    c=cfg['case'].copy();c['locked']=True
    # Keep the same work command and seed so the only intervention is the passive hinge lock (limit, damping and dry friction).
    r=episode(c,'p115',SPEED,frozen(),B,tail=185,limit=18.)
    brief(r)
    audits=[audit(p) for p in (A,B)]
    assert r['opened'] and not r['power'] and not r['success'] and r['stable'] and r['cleared'] and r['touched']
    with np.load(A) as a,np.load(B) as b:
        assert json.loads(str(b['scenario']))=={**json.loads(str(a['scenario'])),'locked':True}
        n=min(len(a['ctrl']),len(b['ctrl']))
        def first(key,end):
            u=a[key][:n,:end];v=b[key][:n,:end]
            t=np.flatnonzero((u!=v).any(1))
            return int(t[0]) if len(t) else n
        idx=first('qpos',36);common=first('ctrl',29)
        assert n>=909
        print('First difference robot qpos',idx,'command',common,flush=True)
        diff=float(abs(a['qpos'][:673,:36]-b['qpos'][:673,:36]).max())
        put(P/'pair.json',dict(intervention='Only case.locked changes (limit, damping and dry friction). Unmodified work mode, same seed, body, speed, residual and unlit initial state.',case=c,controller=sha(D/'frozen.npz'),seed=c['seed'],traces=audits,frames=454,first_robot_difference=idx,first_command_difference=common,max_abs_robot_difference_through_13_44=diff,locked_result=r))
