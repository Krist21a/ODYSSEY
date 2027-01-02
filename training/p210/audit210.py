"""Offline history ablations. Reuse recorded sensor histories, never label them new rollouts."""
from trial import *
import hashlib,platform
def ablate():
    records=[];rng=np.random.default_rng(230017)
    for path in sorted((R/'test').glob('*.json')):
        z=read(path);key=path.stem;c=z['case'];y=oracle(c)
        with np.load(path.with_suffix('.npz')) as logs:
            for method in ['active','fixed','passive']:
                meta=z['methods'][method]
                obs=logs[method];stage=meta['stage']
                pred=predict(stage,obs);np.testing.assert_allclose(pred,meta['probabilities'],rtol=1.e-10,atol=1.e-10)
                noise=obs.copy();noise[:,:-1]+=rng.normal(size=noise[:,:-1].shape)*np.r_[[.00008]*7,[.001]*10,[.00008]*3]
                actions={'intact':obs,'mask':np.zeros_like(obs),'shuffle':obs[-10:][rng.permutation(10)],'noise':noise,'delay40ms':obs[:-2]}
                for name,v in actions.items():
                    p=predict(stage,v)
                    action=4 if p[4]>=.35 else int(p[:4].argmax())
                    records.append(dict(case=key,method=method,kind=name,correct=action==y,
                        binary=(action==4)==(y==4),brier=(p[4]-int(y==4))**2,truth=y,decision=action))
    summary={}
    for method in ('active','fixed','passive'):
        summary[method]={}
        for k in actions:
            row=[x for x in records if x['method']==method and x['kind']==k]
            summary[method][k]={name:np.mean([x[name] for x in row]) for name in ('correct','binary','brier')}
    put(R/'ablation.json',dict(summary=summary,rows=records))
    print(summary['active'])
def pairs():
    # Find a development pair near-identical at low speed but separated by the second excitation.
    a=[]
    for f in (R/'data').glob('25102*.npz'):
        with np.load(f) as x:
            c=json.loads(str(x['case']))
            if c['condition'] in ('damping','friction','tight','normal'):
                a.append((c,x['fixed'][-6:,:7],x['fast'][-6:,:7]))
    rows=[]
    for c,u,v in a:
        for cc,uu,vv in a:
            if c['seed']==cc['seed'] and c['condition']<cc['condition']:
                err=np.sqrt(np.mean((u-uu)**2));err2=np.sqrt(np.mean((v-vv)**2))
                rows.append(dict(first=c,second=cc,low_rmse_rad=err,fast_rmse_rad=err2,ratio=err2/err))
    rows.sort(key=lambda x:-x['ratio'])
    put(R/'dual_speed.json',rows)
    print('paired RMSE ratio',np.median([x['ratio'] for x in rows]),rows[0]['ratio'])
def signature210():
    root=here.parent
    paths=[root/'p203/run/frozen.npz',root/'p116/cabinet.py',root/'p203/locomotion203.py',root/'p20/arm/servo.py',
           root/'p20/probe.py',root/'p20/session.py',root/'p203/reach/transition.py',root/'p203/reach/control.py',
           *sorted(here.glob('*.py')),*sorted((R/'models').glob('*.npz')),*sorted((R/'template').glob('*.npz')),R/'split.json']
    put(R/'provenance.json',dict(python=sys.version,host=platform.platform(),numpy=np.__version__,mujoco=mj.__version__,
        dt=.002,control_dt=.02,gravity=9.81,free_joint=True,actuators=29,
        sha256={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))
if __name__=='__main__':
    assert len(list((R/'test').glob('*.json')))==140
    ablate();pairs();signature210()
