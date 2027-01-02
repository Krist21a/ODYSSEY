"""Report fresh support outcomes separately from retests and targeted development cases."""
from pathlib import Path
import sys
import numpy as np
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path.insert(0,str(T))
from p203.lab.run203 import read,write,table
from p204.lab.report204 import wilson
OUT=O/'support'
KEYS=dict(cruise_speed='巡航速度 m/s',cruise_cm='触地脚距 cm',cadence_spm='着地步频，步/分',
          ss_ms='单支撑时间 ms',short18='脚距小于 18 cm 占比',sway_cm='停车窗口质心横摆 cm',
          max_recoil_cm='落地后质心最大回撤 cm',balance_lag_s='稳定承重延迟 s',position_cm='操作前对位误差 cm',
          lever_peak_N='触杆峰值 N',door_peak_N='触门峰值 N',lever_impulse_Ns='触杆冲量 N·s',material_mm_m='接触点滑移 mm/m',
          slip_mm='旧滑移代理 mm',entry_gap_cm='对位错步 cm',wrist_lead_s='抬腕领先时间 s',work_lean_deg='工作前倾角 °',
          step_control_ms_p99='单回合控制计算 P99 ms',elapsed_ms_p99='单回合含仿真循环 P99 ms')

def totals(xs):
    d=dict(n=len(xs))
    for k in ['arrival','power','fall','false_on','success','stable','cleared','readjust','reloaded','command_count','step_control_over20','elapsed_over20']:
        d[k]=sum(int(r.get(k) or 0) for r in xs)
    d['door']=sum(r['door_contact'] is not None for r in xs)
    d['lever']=sum(r['lever_contact'] is not None for r in xs)
    d['powered_incomplete']=sum(r['power'] and not r['success'] for r in xs)
    for k in KEYS:
        a=[r[k] for r in xs if r.get(k) is not None]
        if a:d[k]=dict(n=len(a),median=np.median(a),p95=np.percentile(a,95),maximum=max(a))
    return d


def report(rows):
    old=read(O/'holdout/trials.json')
    previous={r['seed']:r for r in old+read(O/'extended/trials.json') if r['tag']=='P205'}
    known={i for i,r in previous.items() if not r['success'] and i<2155200}
    active={r['seed']:r for r in rows}
    prior=[r for r in rows if r['split']=='prior']
    test=[r for r in rows if r['split']=='test']
    long=[r for r in rows if r['split']=='extended']
    planned=[active[i] for i in range(2155100,2155116)]
    failed=[active[i] for i in sorted(known)]
    assert set(r['seed'] for r in prior)==known|set(range(2155100,2155116))
    assert not set(previous).intersection(r['seed'] for r in test)
    assert len(test)==100 and len(long)==6
    assert len(set(active))==len(rows)
    summary={tag:totals(data) for tag,data in [('new',test),('seen',prior),('paired16',planned),('known_failures',failed),('long',long)]}
    s=summary['new'];s['wilson95']=wilson(s['success'],s['n'])
    lo,hi=s['wilson95'];write(OUT/'summary.json',summary)
    same=[]
    for r in prior+long:
        p=previous[r['seed']]
        match={k:r.get(k)==p.get(k) for k in ['cruise_speed','cruise_cm','cadence_spm','ss_ms','position_cm']}
        assert all(match[k] for k in ['cruise_speed','cruise_cm','cadence_spm','ss_ms'])
        row=dict(seed=r['seed'],split=r['split'],was_failure=int(r['seed'] in known),planned=int(r in planned),
                 common_samples=r['common_prefix_samples'],same_position=match['position_cm'])
        for name in ['success','arrival','power','fall','lever_peak_N','door_peak_N','material_mm_m','loaded_end','readjust']:
            row['before_'+name]=p.get(name);row['after_'+name]=r.get(name)
        same.append(row)
    table(OUT/'retest.csv',same)
    lines=['# P2.0.5 · 落地后支撑修正','',
        f"在独立的 2158100 至 2158199 新场景中完成 **{s['success']}/100**，Wilson 95% 区间 {lo:.1%} 至 {hi:.1%}。跌倒 {s['fall']} 例，误复电 {s['false_on']} 例。原策略的常规组使用不同场景，两个成功率不能当作逐对受控差值。",'',
        f"这批新场景中，通过对位 {s['arrival']} 例，触门 {s['door']} 例，触杆 {s['lever']} 例，复电 {s['power']} 例。已有 {s['powered_incomplete']} 例在复电后未能完成撤手稳站。",'',
        '[完整记录](trials.csv) · [复测前后逐对表](retest.csv) · [压力转移](rollover.csv) · [落地事件](landings.csv) · [独立验证](verification.json) · [初版报告](../holdout/report.md)','',
        '## 新 100 例','','按回合统计，触门、触杆的峰值覆盖整条轨迹，未接触计为 0 N。','','|指标|有效回合|中位数|第 95 百分位|','|---|---:|---:|---:|']
    for key,name in KEYS.items():
        if key in s:
            z=s[key];lines.append(f"|{name}|{z['n']}|{z['median']:.3f}|{z['p95']:.3f}|")
    lines+=['',f"末次有效前进后，{s['reloaded']} 例发生再卸载，共 {s['readjust']} 次。共 {s['command_count']:,} 个控制周期，纯控制超过 20 ms 共 {s['step_control_over20']} 次，含仿真和记录的循环超过 20 ms 共 {s['elapsed_over20']} 次。",'',
            '## 已见场景与长道复测','',
            f"最初 16 个配对场景与已知 {len(failed)} 个常规失败场景重合 {len(failed)+16-len(prior)} 个，合并去重后 {len(prior)} 个。部分失败用于选择修正参数。下方子集互相重叠，仅作诊断，均未计入新 100 例。",'',
            '|子集|样本数|原策略完成|修正后完成|原策略跌倒|修正后跌倒|','|---|---:|---:|---:|---:|---:|']
    for tag,seq in [('原 16 个配对场景',planned),('已知常规失败',failed),('去重已见场景',prior),('长道复测',long)]:
        p=[previous[r['seed']] for r in seq]
        lines.append(f"|{tag}|{len(seq)}|{sum(x['success'] for x in p)}|{sum(x['success'] for x in seq)}|{sum(x['fall'] for x in p)}|{sum(x['fall'] for x in seq)}|")
    lines+=['','## 原 8 个失败场景','','触力为原始 2 ms 仿真中掌缘与指定部件的峰值，未触碰为 0 N。标有参数选择的样本曾参与支撑修正开发，其余也属于已知异常。','','|种子|参与参数选择|触门峰值 N，前 → 后|触杆峰值 N，前 → 后|修正后完成|','|---|---|---:|---:|---|']
    for r in failed:
        p=previous[r['seed']]
        dev='是' if r['seed'] in {2155107,2155122,2155127,2155135} else '否'
        lines.append(f"|{r['seed']}|{dev}|{p['door_peak_N']:.2f} → {r['door_peak_N']:.2f}|{p['lever_peak_N']:.2f} → {r['lever_peak_N']:.2f}|{int(r['success'])}|")
    lines+=['','旧场景全部按同一工况核对，停车指令后 0.60 s 前的 qpos、qvel、控制指令与质心数组逐值一致。未发出停车指令的回合核对至原轨迹结束。修正仅在此后启用，步频、触地脚距和巡航单支撑时长与原策略一致。','',
            '## 长道逐例','','|种子|距离 m|净前移 m|完成|跌倒|','|---|---:|---:|---:|---:|']
    cases={x['seed']:x for x in read(O.parent/'run/support/protocol.json')['extended']}
    for r in long:lines.append(f"|{r['seed']}|{cases[r['seed']]['dist']:g}|{r['net_m']:.2f}|{int(r['success'])}|{int(r['fall'])}|")
    bad=[r for r in rows if not r['success']]
    if bad:
        lines+=['','## 未完成轨迹','','|分组|种子|通过对位|复电|稳站|跌倒|','|---|---|---:|---:|---:|---:|']
        for r in bad:lines.append(f"|{r['split']}|{r['seed']}|{int(r['arrival'])}|{int(r['power'])}|{int(r['stable'])}|{int(r['fall'])}|")
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
