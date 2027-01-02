from touch214 import *
import hashlib
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(r):
    x=r.report()
    q,v,c=map(np.array,zip(*r.states))
    stable=bool(np.min(q[:,2])>.58 and np.max(np.linalg.norm(v[-50:,:2],axis=1))<.085 and np.max(np.linalg.norm(q[-50:,4:6],axis=1))<.074)
    wrist=np.asarray([g[1] for g in r.samples])
    good=bool(stable and wrist[-500:].max()<.1 and x['pwr'] and x['f']<=20 and x['imp']<=2.5 and x['side']<1.)
    return dict(x,stable=stable,task=good,aggregate=bool(good and x['pair']>=50 and x['arc']>.01))
def run(tag='take',case=SCENE,feedback=True):
    p=np.load(RUN/'adaptive_best.npz')['p'];law=Sensor(p[13:]) if feedback else None
    a=Trial(case,True).walk().play(ctrl(p[:13]),law=law)
    result=check(a)
    if tag:
        a.store(RUN/(tag+'.npz'))
        result.update(p=p.tolist(),feedback=feedback,trace=law.trace if law else [],sha256=sha(RUN/(tag+'.npz')))
        (RUN/(tag+'.json')).write_text(json.dumps(result,indent=1))
    return result
if __name__=='__main__':
    r=run()
    print({k:v for k,v in r.items() if k not in ['trace','p']})
    assert r['aggregate']
    print('no feedback',run('nogate',feedback=False)['pair'])
