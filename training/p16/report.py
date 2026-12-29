"""Reduce the frozen results. Bootstrap uses matched random scenarios, never individual frames."""
from league import *
from statistics import mean,median
def brief(rows):
    keys=['survived','stop','success','step','step_ok']
    out={'n':len(rows)}
    for k in keys:
        if k in rows[0]:out[k]=sum(r[k] for r in rows)
    for k in ['slip_mm','peak','distance','turn','err_rad','err_m','v_eff','w_eff','lifts','steps']:
        if k in rows[0]:out['mean_'+k]=mean(r[k] for r in rows)
    if 'side' in rows[0]:
        out['mean_abs_lateral_m']=mean(abs(r['side']) for r in rows)
        out['mean_net_displacement_m']=mean(math.hypot(r['x'],r['y']) for r in rows)
    if 'recovery_s' in rows[0]:
        times=[r['recovery_s'] for r in rows if r['recovery_s']!=None]
        out['median_recovery_s']=median(times) if times else None
        out['negative_x']=[sum(r['success'] for r in rows if r['direction']=='X-'),sum(r['direction']=='X-' for r in rows)]
    return out

def main():
    rows=json.loads((OUT/'episodes.json').read_text())
    meta=json.loads((OUT/'audit.json').read_text())
    tr={r['seed']:r for r in meta['triggers']}
    assert meta['episodes']==len(rows) and meta['control_steps']==sum(r['n'] for r in rows)
    groups=defaultdict(lambda:defaultdict(list))
    for r in rows:
        groups[r['group']][r['policy']].append(r)
    summary={g:{k:brief(s) for k,s in v.items()} for g,v in groups.items()}
    rr=groups['random']
    rng=np.random.default_rng(162347)
    bootstrap=rng.integers(0,len(rr['adaptive']),size=(20000,len(rr['adaptive'])))
    diff={}
    for name in rr:
        if name=='adaptive':continue
        assert [r['seed'] for r in rr[name]]==[r['seed'] for r in rr['adaptive']]
        d=np.array([r['success']-o['success'] for r,o in zip(rr['adaptive'],rr[name])])
        diff[name]=dict(wins=int(sum(d>0)),losses=int(sum(d<0)),ties=int(sum(d==0)),
            gain_pp=d.mean()*100,CI95_pp=np.percentile(d[bootstrap].mean(1)*100,[2.5,97.5]).tolist())
    print('Paired differences',diff)
    details=[]
    for r in rows:
        if r['policy']!='adaptive' or not tr[r['seed']]['triggered']:continue
        with np.load(OUT/r['path']) as data:
            c=tr[r['seed']]['first_control_difference']
            a=json.loads(str(data['events']))
            valid=[e for e in a if e['start']>=c and e['end']>c and np.dot(e['delta'],[math.cos(math.radians(r['angle'])),math.sin(math.radians(r['angle']))])>=.025]
            details.append(dict(group=r['group'],seed=r['seed'],first_control_difference=c,
                         confirmed=bool(valid),success=r['success'],events=valid))
    print('steps per group',Counter((r['group'],r['confirmed'],r['success']) for r in details))
    training={}
    for p in RUN.glob('*/progress.jsonl'):
        steps=[json.loads(x) for x in p.read_text().splitlines()]
        folder=p.parent
        initial=np.load(folder/'initial.npy')
        with np.load(folder/'state.npz') as state:
            assert np.array_equal(state['best'],np.load(folder/'best.npy'))
            assert state['iteration']==len(steps) and state['steps']==steps[-1]['steps']
            assert np.isfinite(state['C']).all() and np.isfinite(state['mean']).all()
            assert np.linalg.norm(initial-state['best'])>1e-6
        training[p.parent.name]=steps[-1]
    print('Training',[(k,v['iteration'],v['steps'],round(v['delta'],4)) for k,v in training.items()])
    doc=dict(metrics=summary,training=training,contrasts_random=diff,post_trigger_events=details)
    (OUT/'report.json').write_text(json.dumps(doc,indent=2,ensure_ascii=False),encoding='utf8')

if __name__=='__main__':main()
