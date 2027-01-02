from trial212 import *
import csv
def row(c,r,name):
    avail=oracle(c)!=4
    budget=r['peak']<=20 and r['impulse']<=2.5
    return dict(seed=c['seed'],condition=c['condition'],method=name,available=avail,friction=c['friction'],damping=c['damping'],
       locked=c['locked'],action=r['action'],prob=r['prob'],stage=r.get('stage',''),rate=r.get('rate'),
       first_t=r.get('first_t'),decision_t=r['decision_t'],peak=r['peak'],impulse=r['impulse'],duration=r['duration'],
       probe_angle=r['probe_angle'],probe_peak=r['probe_peak'],pre_power=r.get('pre_power',False),contact=r['contact'],
       success=r['success'],safe_success=budget and r['success'],safe_exit=r['safe'],outside=not budget,
       false_power=not avail and r['power'],false_reject=avail and r['action']=='reject',missed_reject=not avail and r['action']!='reject',
       fall=r['fall'],stable=r['stable'],clear=r['clear'],tripped=r['tripped'],brier=(r['prob']-int(avail))**2)
def summary(rows):
    s={'n':len(rows)}
    for k in ('success','safe_success','safe_exit','outside','false_power','false_reject','missed_reject','fall','stable','clear','tripped','pre_power','contact'):
        s[k]=sum(int(e[k]) for e in rows)
    for k in ('peak','impulse','duration','probe_angle','probe_peak'):
        s[k]=np.percentile([e[k] for e in rows],[50,95,100]).tolist()
    s['brier']=float(np.mean([r['brier'] for r in rows]))
    return s
def report(split):
    stress=split=='stress'
    methods=['clean','noise','delay','translated','jump','shuffled','masked'] if stress else ['constant','passive','fixed','active','assisted','privileged']
    root=D12/'stress' if stress else D12
    n=3 if stress else 20
    records=[]
    files=sorted((D12/split).glob('253*.json'))
    assert len(files)==n*7,(split,len(files))
    for p in files:
        z=read(p)
        for k in methods:records.append(row(z['case'],z['methods'][k],k))
    with (root/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    sizes={};sets={};stats={}
    for m in methods:
        a=[r for r in records if r['method']==m]
        by={k:[r for r in a if r['condition']==k] for k in sorted(set(x['condition'] for x in a))}
        by.update(all=a,operable=[x for x in a if x['available']])
        sets[m]=by;sizes[m]={k:summary(v) for k,v in by.items()}
    fixed=np.random.default_rng(21651).integers(n,size=(10000,n))
    if not stress:
        for m in methods:
            if m=='active':continue
            out={}
            for g,x in [('operable','success'),('operable','safe_success'),('operable','peak'),('operable','impulse'),
                        ('locked','safe_exit'),('locked','peak'),('locked','impulse'),('overload','safe_exit')]:
                def values(tag):return np.array([e[x] for e in sets[tag][g]],float).reshape(n,-1).mean(1)
                assert [(r['seed'],r['condition']) for r in sets['active'][g]]==[(r['seed'],r['condition']) for r in sets[m][g]]
                d=values('active')-values(m)
                out[g+'_'+x]=[d.mean(),*np.percentile(d[fixed].mean(1),[2.5,97.5])]
            stats[m]=out
    put(root/'summary.json',dict(summary=sizes,active_minus_control=stats))
    lines=['# P2.1.2 '+('三初态压力测试' if stress else '独立留出验证'),'',
       f'{n} 个初态分别配对 7 种柜况。每组包括 {n*5} 个可操作、{n} 个机械锁死和 {n} 个过载样本。安全预算为峰值 20 N、冲量 2.5 N·s。','',
       '|方法|复电稳站|预算内复电|误拒|锁死安全退出|过载安全退出|锁死峰力中位 / P95 N|锁死冲量中位 / P95 N·s|跌倒|误复电|',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m,s in sizes.items():
        a,b,c,d=s['operable'],s['locked'],s['overload'],s['all']
        lines.append(f"|{m}|{a['success']}/{5*n}|{a['safe_success']}/{5*n}|{a['false_reject']}|{b['safe_exit']}/{n}|{c['safe_exit']}/{n}|{b['peak'][0]:.2f} / {b['peak'][1]:.2f}|{b['impulse'][0]:.3f} / {b['impulse'][1]:.3f}|{d['fall']}|{d['false_power']}|")
    lines+=['','## 可操作柜的代价','','|方法|峰力中位 / P95 / 最大 N|冲量中位 / P95 / 最大 N·s|耗时中位 / P95 s|超预算|','|---|---:|---:|---:|---:|']
    for m,s in sizes.items():
        a=s['operable'];p=a['peak'];i=a['impulse'];v=a['duration']
        lines.append(f"|{m}|{p[0]:.2f} / {p[1]:.2f} / {p[2]:.2f}|{i[0]:.3f} / {i[1]:.3f} / {i[2]:.3f}|{v[0]:.2f} / {v[1]:.2f}|{a['outside']}|")
    if not stress:
        lines+=['','## 主动组减去对照的均差和双侧 95% 区间','','同一初态内七个柜况保持配对，按 20 个初态聚类重采样 10,000 次。零差区间不表示总体失败概率为零。','']
        for m,out in stats.items():
            lines+=['### 对照 '+m,'']
            for k,z in out.items():
                unit='N' if k.endswith('peak') else 'N·s' if k.endswith('impulse') else '百分点'
                a,b,c=np.array(z)*(100 if unit=='百分点' else 1.)
                lines.append(f'- {k} 为 {a:.3f} [{b:.3f}, {c:.3f}] {unit}')
            lines.append('')
    lines+=['','## 分层数据','','|组别|柜况|复电|预算内复电|未通电且稳站未超限|最大峰力 N|最大冲量 N·s|跌倒|','|---|---|---:|---:|---:|---:|---:|---:|']
    for m in methods:
        for k in ('normal','tight','friction','damping','ood','locked','overload'):
            a=sizes[m][k]
            lines.append(f"|{m}|{k}|{a['success']}|{a['safe_success']}|{a['safe_exit']}|{a['peak'][2]:.2f}|{a['impulse'][2]:.3f}|{a['fall']}|")
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines[:14]),flush=True)
if __name__=='__main__':
    report('test')
    if len(list((D12/'stress').glob('253*.json')))==21:report('stress')
