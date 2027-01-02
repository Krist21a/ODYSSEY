from pathlib import Path
import json,numpy as np, csv
X=Path(__file__).resolve().parent
data=[]
def summarize(a):
    ok=[r for r in a if r['work']];rej=[r for r in a if not r['work']]
    return [sum(r['success'] for r in ok),sum(r['budget'] for r in ok),sum(r['exit'] for r in rej),sum(r['fall'] for r in a),sum(r['power'] for r in rej),np.median([r['peak'] for r in ok])]
lines=['# 走近与触杆的交叉验证','','8 个未参与训练的初态，每个初态配 7 个柜况，包括 5 个可操作柜、锁死、过载。合计每组 56 条连续回合。相同机器人与 2 ms 动力学，门与控制杆由物理接触驱动。P211 使用同初态的正常柜校准、模拟接触力与 5 mm 末段卸力。P212 只用一个独立训练初态的动作模板，试探和施力只读取本体历史。走近使用名义几何及仿真姿态，前缀在接触前结束。','','|步态|操作|完成 /40|预算内 /40|安全退出 /16|跌倒 /56|误通电 /16|可操作峰值中位 N|','|---|---|---:|---:|---:|---:|---:|---:|']
groups={}
for g in ['P205','P206']:
    for tag,folder in [('P211',X),('P212',X),('P212 对齐',X/'aligned')]:
        a=[]
        for p in sorted(folder.glob(f'25*_{g}_*.json')):
            row=json.loads(p.read_text());c=row['case'];r=row[tag.split()[0]]
            w=c['condition'] not in ('locked','overload')
            limit=r['peak']<=20 and r['impulse']<=2.5
            a.append(dict(gait=g,arm=tag,seed=c['seed'],kind=c['condition'],work=w,success=r['success'],power=r['power'],fall=r['fall'],peak=r['peak'],impulse=r['impulse'],budget=limit and r['success'],exit=limit and r['stable'] and r['clear'] and not r['fall'] and not r['power']))
        assert len(a)==56
        data.extend(a);groups[g,tag]=a
        v=summarize(a)
        lines.append('|'+g+'|'+tag+'|'+'|'.join(map(str,v[:-1]))+f'|{v[-1]:.2f}|')
with (X/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
lines+=['','预算要求真实杆峰力不超过 20 N，冲量不超过 2.5 N·s。未接触便拒绝也可能在锁死或过载组满足安全退出，需同时看正常柜。P205 接 P212 的 56 例均未产生杆接触，独立固定模板不能直接跨步态使用。P212 对齐是看到失败后补的诊断，对两种步态统一采用原 P203 操作模板，从其抬臂起点接入，保留当前物理状态。使用相同初态，不能当作新增独立验证。','','以下为每初态五种可操作柜完成比例的配对平均差。按初态聚类自举 10000 次，取 95% 百分位区间。有效独立样本数为 8。','']
for g in ['P205','P206']:
    for tag in ['P212','P212 对齐']:
        def rate(t):
            a=groups[g,t];return np.array([np.mean([r['success'] for r in a if r['seed']==i and r['work']]) for i in range(2522600,2522608)])
        x=rate(tag)-rate('P211');lo,hi=np.percentile(np.random.default_rng(206212).choice(x,(10000,8)).mean(1),[2.5,97.5])
        lines.append(f'- {g} 的 {tag} 相对 P211 为 {100*x.mean():+.1f} 个百分点，区间 [{100*lo:+.1f}, {100*hi:+.1f}]。')
lines+=['','[逐例配对](paired.csv) · [原始交叉试验](combine.py) · [附加对齐试验](interface.py)']
(X/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('\n'.join(lines[6:12]))
