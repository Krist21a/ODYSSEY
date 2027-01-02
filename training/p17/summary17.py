"""Rebuild the descriptive report from the scored trials and optimizer records."""
from collections import Counter,defaultdict
from scores import *

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def median(rows,k):
    v=[r[k] for r in rows if r[k] is not None]
    return float(np.median(v)) if v else None

def report():
    rows=read(OUT/'episodes.json')
    groups=defaultdict(lambda:defaultdict(dict))
    for r in rows:
        block=groups[r['group']][r['policy']]
        assert r['seed'] not in block and (OUT/r['path']).is_file()
        block[r['seed']]=r
    audit=[read(OUT/('audit_'+key+'.json')) for key in ('motion','field')]
    totals={k:sum(a[k] for a in audit) for k in ('sets','episodes','control_steps')}
    assert totals['sets']==len({(r['group'],r['seed']) for r in rows})
    assert totals['episodes']==len(rows) and totals['control_steps']==sum(r['n'] for r in rows)
    table={}
    for g,models in groups.items():
        table[g]={}
        for m,by_seed in models.items():
            assert set(by_seed)==set(models['old'])
            rec=list(by_seed.values())
            passed=[r for r in rec if r['success']]
            table[g][m]=dict(n=len(rec),passed=len(passed),alive=sum(r['survival'] for r in rec),
                reasons=Counter(r['reason'] for r in rec),
                contact_episodes=sum(r['unsafe_contact'] for r in rec),
                median_among_passed={k:median(passed,k) for k in
                  ('reacquire_s','reacquire2_s','miss_m','slip_mm','max_drift_m','yaw_error_deg')})
    rng=np.random.default_rng(7127901)
    pairs=[]
    for g,ref,exp in [('one','old','mixed'),('one','prior','mixed'),('chain','old','mixed'),
                      ('brake','old','mixed'),('lowpush','mixed','low'),('lowpush','old','low')]:
        a,b=groups[g][ref],groups[g][exp]
        diff=np.array([b[s]['success']-a[s]['success'] for s in sorted(a)])
        resample=rng.choice(diff,size=(20000,len(diff))).mean(axis=1)*100
        pairs.append(dict(group=g,baseline=ref,test=exp,n=len(diff),gain_pp=float(diff.mean()*100),
                    ci95_pp=np.quantile(resample,[.025,.975]).tolist(),
                    wins=int((diff>0).sum()),losses=int((diff<0).sum()),ties=int((diff==0).sum())))
    stages={}
    for file in sorted(RUN.glob('*/progress.jsonl')):
        folder=file.parent
        cfg=read(folder/'config.json')
        for key,h in cfg['hashes'].items():
            p=HERE.parents[1]/key.replace(chr(92),'/')
            assert hashlib.sha256(p.read_bytes()).hexdigest()==h,p
        records=[json.loads(line) for line in file.read_text().splitlines()]
        stat=records[-1]
        assert [r['iteration'] for r in records]==list(range(1,stat['iteration']+1))
        with np.load(folder/'state.npz',allow_pickle=False) as z:
            assert np.array_equal(z['best'],np.load(folder/'best.npy'))
            for k in ('iteration','steps','valid_steps'):assert stat[k]==int(z[k])
            assert np.isfinite(z['C']).all()
            np.random.default_rng().bit_generator.state=json.loads(str(z['rng']))
        stages[folder.name]={k:stat[k] for k in ('iteration','steps','valid_steps','delta','best_dev')}
    training={k:sum(a[k] for a in stages.values()) for k in ('iteration','steps','valid_steps')}
    search=[read(RUN/'starts/search.json'),read(RUN/'tread/summary.json')]
    training.update(screen_steps=sum(s['steps'] for s in search),screen_episodes=sum(s['episodes'] for s in search))
    values=dict(test=totals,by_group=table,paired=pairs,bootstrap=dict(seed=7127901,reps=20000,unit='within-group paired scenario seed'),
                train=training,stages=stages,feedback=read(OUT/'feedback17.json')['summary'],footfalls=read(OUT/'footfalls17.json')['summary'])
    (OUT/'report.json').write_text(json.dumps(values,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(totals,training)
    for d in pairs:print(d)
    for g,m in [('one','mixed'),('chain','mixed'),('brake','mixed'),('lowpush','low'),('riser','ledge'),('high','ledge')]:
        print(g,m,table[g][m])
if __name__=='__main__':report()
