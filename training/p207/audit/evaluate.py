"""Deterministic pair audits. Existing cached replay results are used only on matching dependencies."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from p207.audit.replay import *
from concurrent.futures import ProcessPoolExecutor
import csv,argparse,itertools
SRC=HERE.parent/'traces'
RAW=HERE/'replayed'
PROTO=provenance()
PROTO['code']['p207/audit/evaluate.py']=digest(Path(__file__))

def process(arg):
    path,force=arg
    stem=RAW/path.stem
    out=stem.with_suffix('.json')
    auxfile=stem.with_suffix('.npz')
    if not force and out.exists() and auxfile.exists():
        old=json.loads(out.read_text('utf8'))
        if old['proto']==PROTO and old['row']['sha256']==digest(path) and old['row']['aux_sha']==digest(auxfile):
            return old['row']
    info,aux=inspect(path)
    case=json.loads(str(read(path)['scenario']))
    seed,tag=path.stem.split('_',1)
    check(int(seed)==case['seed'],'seed mismatch')
    key={k:case.get(k) for k in ('seed','request','dist','right','side','mu','g','flat','locked','resistance','jitter')}
    np.savez_compressed(auxfile,**aux)
    info.update(tag=tag,aux_sha=digest(auxfile),condition=json.dumps(key,sort_keys=True))
    save(out,dict(row=info,proto=PROTO))
    return info

def prop(values):
    n=len(values)
    if not n:return dict(n=0)
    s=int(sum(values));p=s/n;z=1.959963984540054
    m=(p+z*z/(2*n))/(1+z*z/n)
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(n=n,count=s,rate=p,wilson95=[max(0,m-h),min(1.,m+h)])
binary=('reported_success','goal_once_and_stable','goal_at_end_and_stable','fall_any','end_1s_stable')
continuous=('travel_m','cruise_mps','step_cm','cadence_spm','cruise_hits','dual_fraction','flight_fraction','contra_r','wrist_spread_cm','joint_jerk_rms',
    'clearance_p95_cm','pelvis_height_cm','peak_bw','slip_mm_m','abs_work_J_m','com_std_cm','final_error_cm','stop_sway_cm','stop_back_mm','max_tilt_deg')
def summarize(rows):
    summary=dict(n=len(rows),seeds=[z['seed'] for z in rows])
    for k in binary:
        summary[k]=prop([z[k] for z in rows if z.get(k)!=None])
    for k in continuous:
        data=[z[k] for z in rows if z.get(k)!=None]
        if data:summary[k]=dict(n=len(data),median=median(data),p95=np.percentile(data,95))
    return summary

def paired(a,b):
    rng=np.random.default_rng(2179801)
    p={}
    for key in binary+continuous:
        delta=np.array([float(y[key])-float(x[key]) for x,y in zip(a,b) if x.get(key)!=None and y.get(key)!=None])
        if not len(delta):continue
        stat=np.mean if key in binary else np.median
        ci=None
        if len(delta)>=4:
            sims=rng.choice(delta,(5000,len(delta)),replace=True)
            ci=np.percentile(stat(sims,axis=1),[2.5,97.5])
        p[key]=dict(n=len(delta),delta=stat(delta),paired_bootstrap95=ci)
        if key in binary:p[key].update(new_only=int((delta>0).sum()),old_only=int((delta<0).sum()))
    return p
def validate(rows):
    data={}
    for r in rows:
        s=data.setdefault(r['seed'],{})
        if s:
            for k in ('reset_sha256','condition'):
                check(next(iter(s.values()))[k]==r[k],'pair mismatched '+k+' for '+str(r['seed']))
        check(r['tag'] not in s,'duplicate record')
        s[r['tag']]=r
    return data

def overview(rows):
    data=validate(rows)
    tags=sorted(set(r['tag'] for r in rows))
    by_tag={k:summarize([r for r in rows if r['tag']==k]) for k in tags}
    paired_deltas={}
    for tag,tag2 in itertools.combinations(tags,2):
        if tag2=='P206':tag,tag2=tag2,tag
        common=[s for s in data.values() if tag in s and tag2 in s]
        if common:
            paired_deltas[tag2+' minus '+tag]=paired([s[tag] for s in common],[s[tag2] for s in common])
    return dict(by_tag=by_tag,deltas=paired_deltas,counts={str(k):list(v) for k,v in data.items()})

def report(rows,dst):
    combined=overview(rows)
    by_tag=combined['by_tag'];data=combined['counts']
    grid=HERE.parent/'run/baseline_cases.json'
    expected={}
    if grid.exists():
        for c in json.loads(grid.read_text('utf-8-sig')):
            expected[c['seed']]=c
        for r in rows:
            if r['seed'] not in expected:continue
            for name,value in json.loads(r['condition']).items():
                check(expected[r['seed']].get(name)==value,f"baseline mismatch {r['seed']} {name}")
    strata={}
    for r in rows:
        group=f"{r['goal']:g}m_{r['request']:.3f}mps"
        strata.setdefault(group,[]).append(r)
    save(dst/'strata.json',{k:overview(v) for k,v in strata.items()})
    save(dst/'summary.json',dict(software=PROTO,**combined,grid_sha=digest(grid) if grid.exists() else None,
        absent={tag:sorted(set(expected)-set(info['seeds'])) for tag,info in by_tag.items()},
        note='Only the recorded trajectories in this audit are counted. All observed outcomes retained. Missing measurements are excluded per metric. Bootstrap over paired seeds. Binary deltas are absolute rate differences. Other deltas are medians of paired differences.'))
    with (dst/'cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    print('exact replays',len(rows),'seeds',len(data),flush=True)
    for k,v in by_tag.items():
        print(k,'n',v['n'],'falls',v['fall_any']['count'],'stable',v['end_1s_stable']['count'],
              'common dock',v['goal_once_and_stable']['count'],'final dock',v['goal_at_end_and_stable']['count'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,choices=(1,2),default=2)
    p.add_argument('--redo',action='store_true')
    p.add_argument('--pattern',default='*.npz')
    p.add_argument('--folder',default='release')
    args=p.parse_args()
    RAW.mkdir(parents=True,exist_ok=True)
    paths=sorted(SRC.glob(args.pattern))
    check(len(paths)>0,'no recorded traces')
    out=HERE/args.folder
    with ProcessPoolExecutor(args.jobs) as pool:
        rows=[]
        for row in pool.map(process,[(path,args.redo) for path in paths]):
            rows.append(row)
            if len(rows)%8==0 or len(rows)==len(paths):print(len(rows),len(paths),row['path'],flush=True)
    report(rows,out)
