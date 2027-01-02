"""Paired data; intervals cluster all seven scenarios belonging to a single initialization."""
from trial211 import *
import csv,hashlib,platform
def observation(c,r,name):
    valid=oracle(c)!=4;budget=r['peak']<=20 and r['impulse']<=2.5
    return dict(seed=c['seed'],condition=c['condition'],operator=name,damping=c['damping'],friction=c['friction'],
        available=valid,decision_t=r['decision_t'],action=r['action'],probability=r['prob'],success=r['success'],
        budget_success=bool(r['success'] and budget),over=not budget,
        safe_exit=r['safe'],false_power=not valid and r['power'],false_reject=valid and r['action']=='reject',
        failed_reject=not valid and r['action']!='reject',peak=r['peak'],impulse=r['impulse'],stable=r['stable'],clear=r['clear'],
        fall=r['fall'],tripped=r['tripped'],duration=r['duration'],probe_peak=r['probe_peak'],probe_angle=r['probe_angle'],
        contact=r['contact'],activation=r['power_t'],trim_mm=r.get('trim_mm',0.),brier=(r['prob']-valid)**2,
        estimate_ms=r.get('compute_ms',None))
def total(rows):
    s={'n':len(rows)}
    for field in ('success','budget_success','over','safe_exit','false_power','false_reject','failed_reject','stable','clear','fall','tripped','contact'):
        s[field]=sum(bool(x[field]) for x in rows)
    for field in ('peak','impulse','duration','probe_peak','probe_angle','estimate_ms'):
        a=[x[field] for x in rows if x[field] is not None]
        if a:s[field]=np.percentile(a,[50,95,99,100]).tolist()
    s['brier']=np.mean([x['brier'] for x in rows])
    s['trimmed']=sum(x['trim_mm']>0 for x in rows)
    return s
def experiment(guard=False):
    rows=[]
    if not guard:
        for tag,sub in [('P210','base'),('P211','test'),('no_force','noforce')]:
            paths=sorted((OUT211/sub).glob('*.json'));assert len(paths)==140
            for p in paths:
                z=read(p);rows.append(observation(z['case'],z['result'],tag))
                if tag=='no_force':
                    f=read(OUT211/'test'/p.name)['result']
                    assert f['action']==z['result']['action'] and f['prob']==z['result']['prob']
        methods=['P210','P211','no_force']
        target='P211'
    else:
        paths=sorted((OUT211/'guard').glob('25214*.json'));assert len(paths)==56
        methods=['P211','guard'];target='guard'
        for p in paths:
            z=read(p)
            for k in methods:rows.append(observation(z['case'],z[k],k))
    root=OUT211/'guard' if guard else OUT211
    with (root/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={};allgroups={};intervals={}
    for m in methods:
        a=[r for r in rows if r['operator']==m]
        sets={k:[r for r in a if r['condition']==k] for k in sorted(set(x['condition'] for x in a))}
        sets.update(operable=[r for r in a if r['available']],all=a)
        summary[m]={k:total(v) for k,v in sets.items()}
        allgroups[m]=sets
    n=8 if guard else 20
    ids=np.random.default_rng(21141).integers(0,n,size=(10000,n))
    for m in methods:
        if m==target:continue
        stats={}
        for g,k in [('operable','success'),('operable','budget_success'),('operable','peak'),('operable','impulse'),('locked','peak'),('locked','impulse'),('locked','safe_exit')]:
            def values(a):return np.array([x[k] for x in allgroups[a][g]],float).reshape(n,-1).mean(1)
            assert [(x['seed'],x['condition']) for x in allgroups[m][g]]==[(x['seed'],x['condition']) for x in allgroups[target][g]]
            diff=values(target)-values(m)
            stats[g+'_'+k]=[diff.mean(),*np.percentile(diff[ids].mean(1),[2.5,97.5])]
        intervals[m]=stats
    put(root/'summary.json',dict(summary=summary,difference=intervals))
    lines=['# '+('P211 Guard 独立验证' if guard else 'P2.1.1 留出复核'),'',
      f'{n} 个新初态 × 7 种条件，每种策略有 {5*n} 个可操作、{n} 个锁死和 {n} 个过载工况。','',
      '|方法|复电稳站|预算内复电|误拒|锁死安全退出|过载安全退出|锁死峰力中位 / P95 N|锁死冲量中位 / P95 Ns|跌倒|误复电|',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m,s in summary.items():
        a,b,c,d=s['operable'],s['locked'],s['overload'],s['all']
        lines.append(f"|{m}|{a['success']}/{a['n']}|{a['budget_success']}/{a['n']}|{a['false_reject']}|{b['safe_exit']}/{n}|{c['safe_exit']}/{n}|{b['peak'][0]:.2f} / {b['peak'][1]:.2f}|{b['impulse'][0]:.3f} / {b['impulse'][1]:.3f}|{d['fall']}|{d['false_power']}|")
    lines+=['','## 可操作柜风险','',
      '|方法|峰值 P50 / P95 / 最大 N|冲量 P50 / P95 / 最大 Ns|耗时 P50 / P95 s|超预算|',
      '|---|---:|---:|---:|---:|']
    for m,s in summary.items():
        a=s['operable'];p=a['peak'];i=a['impulse'];v=a['duration']
        lines.append(f"|{m}|{p[0]:.2f} / {p[1]:.2f} / {p[3]:.2f}|{i[0]:.3f} / {i[1]:.3f} / {i[3]:.3f}|{v[0]:.2f} / {v[1]:.2f}|{a['over']}|")
    lines+=['','## '+target+' 减去对照的配对均差（95% 区间）','',
            '按初态聚类，保持同一初态内的条件配对。固定种子重采样 10,000 次。区间为百分位区间，比例使用百分点，零差区间不代表总体风险为零。','']
    for m,stats in intervals.items():
        lines+=['### 对照 '+m,'']
        for k,x in stats.items():
            unit='N' if k.endswith('peak') else 'N·s' if k.endswith('impulse') else '百分点'
            a,b,c=np.array(x)*(100 if unit=='百分点' else 1.)
            lines.append(f'- {k} 为 {a:.3f} [{b:.3f}, {c:.3f}] {unit}')
        lines.append('')
    lines+=['## 分层数据','','|方法|工况|复电|预算内复电|安全退出|峰力最大 N|冲量最大 Ns|保护触发|','|---|---|---:|---:|---:|---:|---:|---:|']
    for m in methods:
        for k in ('normal','tight','friction','damping','ood','locked','overload'):
            a=summary[m][k]
            lines.append(f"|{m}|{k}|{a['success']}|{a['budget_success']}|{a['safe_exit']}|{a['peak'][3]:.3f}|{a['impulse'][3]:.3f}|{a['tripped']}|")
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines[:18]),flush=True)
if __name__=='__main__':
    experiment()
    if (OUT211/'guard'/'2521407_ood.json').exists():experiment(True)
