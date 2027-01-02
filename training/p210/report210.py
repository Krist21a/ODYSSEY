"""Paired summaries clustered by robot initialization. No mixing OOD with a locked failure."""
from trial import *
import csv
METHODS=['P203','slow','passive','fixed','active','assisted','oracle']
def rows():
    for file in sorted((R/'test').glob('*.json')):
        z=read(file);c=z['case'];ok=oracle(c)!=4
        for m in METHODS:
            if m in ('P203','slow'):
                p=R/'legacy'/f"{file.stem}_{m}.json"
                if not p.exists():continue
                r=read(p)['result']
                r.update(peak=r['lever_peak_N'],impulse=r['impulse_l'],clear=r['cleared'])
            else:r=z['methods'][m]
            budget=r['peak']<=20 and r['impulse']<=2.5
            safe=bool(r['clear'] and r['stable'] and not r['power'] and not r['fall'] and budget)
            prob=r.get('prob',None)
            yield dict(seed=c['seed'],condition=c['condition'],method=m,damping=c['damping'],friction=c['friction'],operable=ok,
                power=bool(r['power']),success=bool(r['success']),safe_success=bool(r['success'] and budget),
                safe_exit=safe,incorrect_power=not ok and bool(r['power']),fall=r['fall'],clear=r['clear'],stable=r['stable'],
                duration=r['duration'],peak=r['peak'],impulse=r['impulse'],over20=r['peak']>20,over25Ns=r['impulse']>2.5,
                action=r.get('action',''),stage=r.get('stage',''),prob=prob,mistaken_reject=ok and r.get('action')=='reject',
                tripped=r.get('tripped',False),decision_t=r.get('decision_t'),probe_angle=r.get('probe_angle'),
                brier=(prob-ok)**2 if prob is not None else None)
def summarize(a):
    z={'n':len(a)}
    for k in ('success','safe_success','safe_exit','power','incorrect_power','fall','over20','over25Ns','mistaken_reject','tripped','clear','stable'):
        z[k]=sum(int(x[k]) for x in a)
    for k in ('peak','impulse','duration','probe_angle'):
        v=[x[k] for x in a if x[k]!=None]
        if v:z[k]=np.percentile(v,[50,95,100]).tolist()
    if a[0]['prob'] is not None:z['brier']=float(np.mean([x['brier'] for x in a]))
    return z
def make():
    data=list(rows()); assert len(data)==980,len(data)
    with (R/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    sums={};stats={}
    for m in METHODS:
        a=[r for r in data if r['method']==m]
        x={k:[r for r in a if r['condition']==k] for k in sorted(set(r['condition'] for r in a))}
        x.update(all=a,operable=[r for r in a if r['operable']])
        sums[m]={k:summarize(v) for k,v in x.items()}
    rng=np.random.default_rng(923033)
    draws=rng.integers(20,size=(10000,20))
    for m in METHODS:
        if m=='active':continue
        stats[m]={}
        for k,scope in [('success','operable'),('safe_success','operable'),('peak','locked'),('safe_exit','locked')]:
            def values(which):
                a=[float(r[k]) for r in data if r['method']==which and (r['operable'] if scope=='operable' else r['condition']==scope)]
                return np.array(a).reshape(20,-1).mean(1)
            diff=values('active')-values(m)
            stats[m][scope+'_'+k]=[diff.mean(),*np.percentile(diff[draws].mean(1),[2.5,97.5])]
    put(R/'summary.json',dict(summary=sums,paired_cluster_bootstrap=stats))
    names={'slow':'既有减速','passive':'单速反馈','fixed':'固定试探','active':'主动试探','oracle':'特权动作','assisted':'模拟力辅助','P203':'冻结 P203'}
    body=['# P2.1.0 留出集','',
        '20 个未见机器人初态，每个初态匹配 7 个柜况。每种方法有 100 个可操作、20 个机械锁死和 20 个过载柜。','',
        '|方法|复电稳站 /100|预算内复电 /100|误拒 /100|锁死安全退出 /20|过载安全退出 /20|锁死峰力 P50 / P95 N|锁死冲量 P50 Ns|跌倒 /140|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m,s in sums.items():
        a,b,c=s['operable'],s['locked'],s['overload'];d=s['all']
        fr=str(a['mistaken_reject']) if m not in ('P203','slow') else '—'
        body.append(f"|{names[m]}|{a['success']}|{a['safe_success']}|{fr}|{b['safe_exit']}|{c['safe_exit']}|{b['peak'][0]:.2f} / {b['peak'][1]:.2f}|{b['impulse'][0]:.3f}|{d['fall']}|")
    body+=['','以控制器触发撤手后最后 1 s 的接触、腕部净空、双脚支撑、躯干倾角和基座速度判定稳站。预算内要求峰值 ≤20 N，冲量 ≤2.5 Ns。旧版的冲量来自原互锁有效接触累积，新版为掌杆全时积分，低于有效阈值的微小力仅在新版计入。','',
          '## 主动试探减去对照','',
          '同初态聚类，保留同一初态的全部柜况，10,000 次配对重采样给出均值差和双侧 95% 区间，样本独立单位为 20 个初态。','',
          '|对照|复电差（百分点）|预算内复电差（百分点）|锁死峰力均值差 N|锁死安全退出差（百分点）|','|---|---:|---:|---:|---:|']
    for m,row in stats.items():
        fields=[]
        for key,v in row.items():
            a,b,c=np.array(v)*(1. if key.endswith('peak') else 100.)
            fields.append(f'{a:.2f} [{b:.2f}, {c:.2f}]')
        body.append('|'+names[m]+'|'+'|'.join(fields)+'|')
    body+=['','## 主动策略的可操作分层','','|工况|复电|预算内复电|峰值 P50 / P95 / 最大 N|冲量 P50 / P95 Ns|耗时 P50 s|','|---|---:|---:|---:|---:|---:|']
    for key in ['normal','tight','friction','damping','ood']:
        v=sums['active'][key];p=v['peak'];q=v['impulse']
        body.append(f"|{key}|{v['success']}/20|{v['safe_success']}/20|{p[0]:.2f} / {p[1]:.2f} / {p[2]:.2f}|{q[0]:.2f} / {q[1]:.2f}|{v['duration'][0]:.2f}|")
    body+=['','所有方法锁死和过载共计误通电 '+str(sum(s['all']['incorrect_power'] for s in sums.values()))+' 次。各方法及分层计数、力和冲量 P50/P95/最大值在 run/summary.json，逐回合在 run/paired.csv。']
    (R/'RESULTS.md').write_text('\n'.join(body)+'\n',encoding='utf-8')
    print('\n'.join(body[:13]))
if __name__=='__main__':make()
