"""Generate the human-readable audit tables from the exact data exports."""
from pathlib import Path
import json
O=Path(__file__).resolve().parent
def get(k):return json.loads((O/k).read_text('utf8'))
def write():
    d=get('release/summary.json')
    a=get('release/actors.json')
    g=get('extended/summary.json')
    p=get('release/strata.json')['4m_0.405mps']
    names={'P206':'P2.0.6','BC':'BC 蒸馏','NoStyle':'无风格奖励对照','PPO':'冻结版 PPO＋蒸馏'}
    out=['# P2.0.7 复核结果','',
         '在 4 m、指令速度 0.405 m/s 的同初态对照里，冻结版和 P2.0.6 的巡航速度接近。冻结版迈步更频繁，触地时双脚前后间距更短。只看停车任务通过率容易漏掉这项退步。','',
         '## 基础 40 个同初态工况','',
         '| 版本 | 记录数 | 原判通过 | 曾到位并稳站 | 终帧仍在位且稳站 | 跌倒 |',
         '| --- | ---: | ---: | ---: | ---: | ---: |']
    for tag,name in names.items():
        x=d['by_tag'][tag]
        out.append('| '+name+' | '+str(x['n'])+' | '+' | '.join(str(x[k]['count']) for k in ('reported_success','goal_once_and_stable','goal_at_end_and_stable','fall_any'))+' |')
    out+=['','低速与高速工况混在总数里。冻结版的 8 次跌倒均发生在 0.6 或 0.8 m/s 指令下。无风格奖励对照与冻结版在训练、再蒸馏及合并方式上也有差异，不能将二者的差距完全归因于风格奖励。','',
        '## 4 m、0.405 m/s 指令的 12 对工况','',
        '| 指标 | P2.0.6 中位数 | 冻结版中位数 | 冻结版减旧版的配对中位差 | 配对 95% 区间 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for name,key,digits in [('巡航速度 m/s','cruise_mps',4),('触地脚距 cm','step_cm',2),('步频 步/分','cadence_spm',2),('足滑 mm/m','slip_mm_m',2),
        ('双支撑比例','dual_fraction',3),('峰值载荷 体重倍数','peak_bw',2),('机械功代理 J/m','abs_work_J_m',1),
        ('腕踝对侧相关系数','contra_r',3),('横向质心偏差标准差 cm','com_std_cm',2),('停车质心横移 cm','stop_sway_cm',2),('停车最大回退 mm','stop_back_mm',2)]:
        x=p['deltas']['PPO minus P206'][key]
        assert x['n']==12
        l,h=x['paired_bootstrap95']
        b,c=[p['by_tag'][k][key]['median'] for k in ('P206','PPO')]
        out.append(f"| {name} | {b:.{digits}f} | {c:.{digits}f} | {x['delta']:+.{digits}f} | [{l:.{digits}f}, {h:.{digits}f}] |")
    out+=['','先对每个种子相减，再求中位数，所以配对中位差通常与两列中位数之差不同。区间由 5,000 次按种子成对重采样得到，描述这批工况的波动。多项指标未校正多重比较，样本量也较小。','',
        '## 冻结版追加 200 次单组测试','',
        '| 目标距离 | 记录数 | 曾到位并稳站 | 终帧仍在位且稳站 | 跌倒 | 巡航 m/s | 触地脚距 cm | 步频 步/分 | 足滑 mm/m |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    assert not g['absent']
    for distance in ('4.0','20.0'):
        x=g['summary'][distance]
        assert x['slip_mm_m']['n']==16
        out.append(f"| {int(float(distance))} m | {x['n']} | {x['goal_once_and_stable']['count']} | {x['goal_at_end_and_stable']['count']} | {x['fall_any']['count']} | {x['cruise_mps']['median']:.3f} | {x['step_cm']['median']:.2f} | {x['cadence_spm']['median']:.1f} | {x['slip_mm_m']['median']:.2f} |")
    out+=['','两组指令均为 0.405 m/s，连续量列出中位数。足滑仅用每组编号最靠前的 16 条按 500 Hz 复核，其余指标按各组 100 条记录计算。此表只描述冻结版，无法据此比较两代的总体成功率。','',
        f"基础组的 {a['traces']} 条新策略轨迹共 {a['commands']:,} 次策略调用，重建关节目标最大绝对误差 {a['worst']['ctrl']:.2e} rad。追加的 {g['verified']} 条共 {g['controls']:,} 次策略调用，最大绝对误差 {g['actor_worst']['ctrl']:.2e} rad。各回合从初态重新积分后与记录一致。",'',
        '[复核与指标定义](README.md) · [基础组逐回合数据](release/cases.csv) · [追加组逐回合数据](extended/cases.csv) · [原速回放](../film/README.md)']
    (O/'RESULTS.md').write_text('\n'.join(out)+'\n','utf8')
if __name__=='__main__':write()
