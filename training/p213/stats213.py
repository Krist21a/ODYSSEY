from pathlib import Path
import os,json,csv,hashlib
import numpy as np
P=Path(__file__).resolve().parent
D=Path(os.environ.get("ODY_213_RUN",str(P/'run')))
def ingest(p):
    x=json.loads(p.read_text('utf8'));c=x['case'];a=x['result']
    label=c['condition'] not in ('locked','overload')
    under=a['peak']<=20 and a['impulse']<=2.5
    work=label and a['success']
    safe=(not label and not a['power'] and a['clear'] and a['stable'] and not a['fall'] and under)
    return dict(version='P212' if p.stem.startswith('old_') else 'P213',seed=c['seed'],gait=c['gait'],condition=c['condition'],operable=label,
       action=a['action'],door=a['door'],contact=a['contact'],empty=not a['contact'],fall=a['fall'],power=a['power'],stable=a['stable'],clear=a['clear'],
       work=work,budget_work=work and under,safe_exit=safe,contact_exit=safe and a['contact'],false_power=not label and a['power'],false_reject=label and a['contact'] and a['action']=='reject',
       over=not under,peak=a['peak'],impulse=a['impulse'],duration=a['duration'],decision_t=a['decision_t'],worker_seconds=a.get('worker_seconds',0),cpu_seconds=a.get('cpu_seconds',0))
def group(rows):
    n=len(rows);assert n
    s={k:sum(int(r[k]) for r in rows) for k in ('operable','door','empty','fall','work','budget_work','safe_exit','contact_exit','false_power','false_reject','over')}
    s['n']=n
    for k in ('peak','impulse'):
        x=[r[k] for r in rows if r['contact']]
        s[k]=[round(float(v),3) for v in np.percentile(x,[50,95,100])] if x else None
    return s
def report():
    rows=[ingest(p) for p in sorted((D/'test').glob('*.json'))]
    assert len(rows)==252 and len(set((r['version'],r['seed'],r['condition'],r['gait']) for r in rows))==252
    with (D/'paired.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    out={};lines=['# P2.1.3 配对留出','', '每组 6 个独立初态，各 7 类阻力。成功列按 5 类可操作柜计，撤手列按 2 类应拒绝柜计。严格退出要求实际触杆、未通电、撤手稳站且在预算内。空挥或直接跌倒不算严格退出。力统计仅含触杆回合。','',
        '| 版本与步态 | 可操作成功 | 预算内成功 | 严格退出 | 未触杆 | 跌倒 | 超限 | 误通电 | P95 峰值 N | P95 冲量 N·s |',
        '|---|---|---|---|---|---|---|---|---|---|']
    for gait in ['P205','P206','P204','all']:
        for version in ['P212','P213']:
            x=[r for r in rows if r['version']==version and (r['gait']==gait or gait=='all')]
            v=group(x);out[version+'_'+gait]=v
            a=v['operable'];b=v['n']-a
            lines.append('| %s %s | %d/%d | %d/%d | %d/%d | %d | %d | %d | %d | %s | %s |'%(version,gait,v['work'],a,v['budget_work'],a,v['contact_exit'],b,v['empty'],v['fall'],v['over'],v['false_power'],*[v[k][1] if v[k] else '—' for k in ('peak','impulse')]))
    rng=np.random.default_rng(21315);ix=rng.integers(6,size=(20000,6))
    for k,denom in [('budget_work',15),('contact_exit',6),('fall',21),('empty',21)]:
        x=np.array([sum((1 if r['version']=='P213' else -1)*int(r[k]) for r in rows if r['seed']==i)/denom for i in range(2533100,2533106)])
        out['delta_'+k]=[round(float(v),4) for v in [x.mean(),*np.percentile(x[ix].mean(1),[2.5,97.5])]]
    lines.extend(['','按初态整簇重抽 20,000 次，P213 减 P212 的预算内成功率差及经验 95% 区间为 '+str(out['delta_budget_work'])+'。仅 6 个独立种子，区间只作描述。','',
        '## 单初态诊断','', 'P204 种子 2533101，未用于模型更新。每行复用 7 个物理条件。双倍噪声对速度测量施加 0.00030 rad/s 标准差。','',
        '| 模式 | 预算内成功 /5 | 严格退出 /2 | 未触杆 | 跌倒 | 超限 | 误通电 |','|---|---|---|---|---|---|---|'])
    extra=[]
    for mode in ['normal','noise','severe','no_prediction','no_tilt']:
        y=[r for r in rows if r['version']=='P213' and r['seed']==2533101 and r['gait']=='P204'] if mode=='normal' else [ingest(p) for p in sorted((D/'stress').glob(mode+'_*.json'))]
        assert len(y)==7
        if mode!='normal':extra+=y
        v=group(y);out['ablation_'+mode]=v
        lines.append('| '+mode+' | '+' | '.join(str(v[k]) for k in ('budget_work','contact_exit','empty','fall','over','false_power'))+' |')
    out['resources']={k:round(sum(r[k] for r in rows+extra),1) for k in ('worker_seconds','cpu_seconds')}
    out['conditions']={s:group([r for r in rows if r['condition']==s and r['version']=='P213']) for s in sorted(set(r['condition'] for r in rows))}
    (D/'RESULTS.md').write_text('\n'.join(lines)+'\n','utf8');print('\n'.join(lines));print(out['resources'])
    (D/'summary.json').write_text(json.dumps(out,indent=2),'utf8')
    files=[*P.glob('*.py'),*(D/'weights').glob('choose*.npz'),*(D/'train').glob('*.npz'),*(D/'prefix').glob('*_kin.npz'),D/'paired.csv',D/'summary.json',D/'domain.json',P.parent/'p212/trial212.py',P.parent/'p211/run/template/2521100.npz']
    (D/'provenance.json').write_text(json.dumps({p.relative_to(P.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.exists()},indent=2),'utf8')
if __name__=='__main__':report()
