"""Compare common initial conditions. Each seed is the unit of analysis."""
from physics import *
from p207.audit import evaluate as ev
import csv
ev.binary+=('cross','any_unload')
ev.continuous+=('mean_step_cm','interval_cv_pct','single_fraction','single_asym_pct','support_com_cm','transfer_ms','transfer_misses','speed_at_60cm','speed_at_20cm','last20cm_sway_cm','post_lock_hits','tiny_late_hits','late_unload_L','late_unload_R','style')
def one(path,model):
    z=json.loads((STATS/path.with_suffix('.json').name).read_text(encoding='utf8'))
    r=z['row']
    assert z['software']==SOURCE and r['exact'] and r['sha256']==digest(path)
    r['style']=None
    if model:
        with np.load(path) as a:
            q=a['qpos'][:,7:36]; t=a['time']
            mask=(t>1)&(t<(r['stop_s'] or t[-1])-.75)
            if mask.sum()>=18:r['style']=model.score(q)[mask].mean()
    return r
def combine(rows,tags):
    groups=ev.validate(rows)
    assert all(set(z)==set(tags) for z in groups.values())
    agg={k:ev.summarize([v[k] for v in groups.values()]) for k in tags}
    diff={}
    if 'New' in tags:
        for k in tags:
            if k=='New':continue
            diff['New-'+k]=ev.paired([v[k] for v in groups.values()],[v['New'] for v in groups.values()])
    return dict(summary=agg,deltas=diff)
def run(tags,start,count,name):
    from p208.style.style208 import Style
    model=Style() if (O.parent/'style/weights.npz').exists() else None
    rows=[one(src(i,k),model) for i in range(start,start+count) for k in tags]
    stats=combine(rows,tags)
    stats['split']={str(d):combine([r for r in rows if r['goal']==d],tags) for d in sorted(set(r['goal'] for r in rows))}
    if len(tags)>1:
        pairs=ev.validate(rows)
        matches=[i for i,z in pairs.items() if all(z[k]['cruise_mps'] is not None for k in tags) and np.ptp([z[k]['cruise_mps'] for k in tags])<=.02]
        stats['matched_seeds']=matches
        if matches:stats['matched']=combine([r for r in rows if r['seed'] in matches],tags)
    stats['style_model']=digest(O.parent/'style/weights.npz') if model else None
    stats['software']={**SOURCE,'statistics':digest(Path(__file__)),'metric':digest(Path(ev.__file__))}
    save(O/(name+'.json'),stats)
    with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    print('Matched on seed:',count,'within 0.020 m/s:',len(stats.get('matched_seeds',[])))
    for key,r in stats['summary'].items():
        print(key,r['n'],{k:r[k].get('count') for k in ev.binary},flush=True)
        print({k:round(float(r[k]['median']),4) for k in ev.continuous if k in r})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--old',action='store_true')
    p.add_argument('--long',action='store_true')
    p.add_argument('--tag',default='New')
    args=p.parse_args()
    if args.long:run([args.tag],2189000,100,'long')
    elif args.old:run(['P206','P207','Mild'],2188000,20,'old')
    else:run(['P206','P207','Mild',args.tag],2188000,20,'paired')
