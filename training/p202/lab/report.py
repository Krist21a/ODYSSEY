"""Summarize pairwise outcomes without conditioning on successful episodes."""
import json
from run import O,SEEDS,write,table
import numpy as np
D=O/'holdout'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def stats(data):
    tags=list(dict.fromkeys(r['tag'] for r in data))
    rows={k:sorted([r for r in data if r['tag']==k],key=lambda r:r['seed']) for k in tags}
    assert all([r['seed'] for r in rr]==list(SEEDS) for rr in rows.values())
    result={};comparisons={}
    keys=sorted({k for r in data for k,v in r.items() if isinstance(v,(int,float)) and k not in ('seed',)})
    def vector(tag,k):
        return np.array([r.get(k) for r in rows[tag]],dtype=float)
    for tag in tags:
        result[tag]={}
        for k in keys:
            vals=vector(tag,k);vals=vals[np.isfinite(vals)]
            if len(vals):result[tag][k]=dict(n=len(vals),mean=vals.mean(),median=np.median(vals),sum=vals.sum(),low=vals.min(),high=vals.max())
    for base in tags[:-1]:
        tag=tags[-1]
        pairs={}
        for k in keys:
            d=vector(tag,k)-vector(base,k)
            d=d[np.isfinite(d)]
            if not len(d):continue
            index=np.random.default_rng(202412).integers(0,len(d),(10000,len(d)))
            lo,hi=np.percentile(d[index].mean(1),[2.5,97.5])
            pairs[k]=dict(n=len(d),mean=d.mean(),median=np.median(d),lo=lo,hi=hi,lower=int(sum(d<0)),equal=int(sum(d==0)),higher=int(sum(d>0)))
        comparisons[tag+'-'+base]=pairs
    write(D/'summary.json',result);write(D/'paired.json',comparisons)
    table(D/'paired.csv',[dict(comparison=k,metric=v,**f) for k,p in comparisons.items() for v,f in p.items()])
    return rows,result,comparisons

NAMES={'P20':'P2.0','P201':'P2.0.1','P202':'P2.0.2'}
FIELDS=[
('success','完成并稳站的回合',0),('fall','跌倒的回合',0),('clean_end','末段无短调整的回合',0),
('readjust','末次有效迈步后再卸载，总次数',0),('small_all','末段净前移不足 6 cm，总次数',0),
('after_swing_ms','末次有效迈步后额外卸载时间，ms',2),
('resway_cm','落地后质心横摆，cm',2),('backtrack_cm','落地后前向回撤，cm',2),
('residual_py_rms','落地后横向动量 RMS，kg·m/s',2),('excess_tv','左足承重占比额外往返',2),
('residual_both','落地后双足各承担 >15% 体重，%',3),('residual_drift_mm','落地后承重球心漂移，mm',2),
('sway_cm','停车指令前 1 秒至后 1.2 秒质心横摆，cm',2),('post_cm','停车指令后 1.2 秒质心横摆，cm',2),
('py_rms','停车指令后横向动量 RMS，kg·m/s',2),('Lroll_rms','停车指令后滚转角动量 RMS，kg·m²/s',2),
('peak_bw','停车窗口总地面力峰值，倍体重',2),('balance_lag_s','双脚稳定承重相对停车指令的延迟，s',2),
('wrist_lead_s','右腕抬起领先骨盆减速至静止的时间，s',2),('wrist_overlap_s','抬腕与行进重叠，s',2),
('cruise_cm','巡航异侧脚落地间距，cm',2),('cruise_speed','巡航速度，m/s',2),
('support_side','巡航单支撑时质心偏向承重侧的比例，%',3),('position_cm','操作开始时水平位置误差，cm',2),
('door_contact','首次触门，s',2),('power_on','首次复电，s',2),
('slip_mm','全回合原记录足滑代理，mm',2),('end_span_cm','末态两脚前后间距，cm',2)]
def report():
    data=read(D/'trials.json')
    rows,summary,pairs=stats(data)
    tags=list(rows)
    names=[NAMES[k] for k in tags]
    n=sum(r['verified_substeps'] for r in data)
    lines=['# G1 末步、承重与复电的独立复算','',
      f'每版 16 个常规留出回合，同一物理情景逐种子配对。合计 {len(data)} 条轨迹、{n:,} 个 2 ms 物理步。另行计算的旧影片样例与困难工况均未混入常规统计。','',
      '## 常规留出结果','',
      '连续量列出各版本中位数，标为回合或总次数的列给出合计。缺值不当作零，括号标出有效样本数。','',
      '|指标|'+'|'.join(names)+'|','|---|'+'---:|'*len(tags)]
    def fmt(tag,k,mode):
        if k not in summary[tag]:return '未观测'
        z=summary[tag][k];val=z['median']
        s=str(int(z['sum'])) if mode==0 else f'{val:.2f}' if mode==2 else f'{100*val:.1f}'
        return s+('' if z['n']==16 else f"（n={z['n']}）")
    for k,label,mode in FIELDS:lines.append('|'+label+'|'+'|'.join(fmt(tag,k,mode) for tag in tags)+'|')
    lines+=['','## 配对差值','',
       f'{names[-1]} 减去对应旧版，按种子计算差值后取均值。括号给出配对自助法 95% 区间。每组重抽 10,000 次，随机种子 202412。未做多重检验校正，小样本区间用于描述研发结果。差值均值与上表的中位数之差含义不同。','',
       '|指标|'+'|'.join(names[:-1])+'|','|---|'+'---:|'*(len(tags)-1)]
    for k,label,mode in FIELDS:
        if k not in ('readjust','resway_cm','backtrack_cm','residual_py_rms','excess_tv','residual_drift_mm','sway_cm','post_cm','balance_lag_s','wrist_lead_s','position_cm','cruise_speed','peak_bw'):continue
        def part(d):
            if k not in d:return '无配对'
            z=d[k]
            return f"{z['mean']:+.3f} [{z['lo']:+.3f}, {z['hi']:+.3f}]"+('' if z['n']==16 else f" n={z['n']}")
        lines.append('|'+label.replace('总次数','次/回合')+'|'+'|'.join(part(d) for d in pairs.values())+'|')
    lines+=['','## 谁又调整了一脚','',
      '落地时刻由每 2 ms 的足底竖直力识别。记录全程最后三次摆脚各自的纵向净位移，单位为厘米。L 表示左脚，R 表示右脚。负值表示后撤，侧移可查 landings.csv。','',
      '|种子|'+'|'.join(names)+'|','|---|'+'---|'*len(tags)]
    for i,seed in enumerate(SEEDS):lines.append('|'+str(seed)+'|'+'|'.join(rows[t][i].get('last3','—') for t in tags)+'|')
    lines+=['','## 阈值敏感性','',
      '下表给出末段未再出现短调整且至少有一次有效迈步的回合数。用不同载荷阈值和最小持续时间重新分割接触，几何阈值固定。','',
      '|卸载判据|'+'|'.join(names)+'|','|---|'+'---:|'*len(tags)]
    for label,key in [('低于体重 1%，持续 60 ms','clean_end_1'),('低于体重 2%，持续 80 ms','clean_end'),('低于体重 5%，持续 100 ms','clean_end_5')]:
        lines.append('|'+label+'|'+'|'.join(fmt(tag,key,0) for tag in tags)+'|')
    lines+=['','## 复核与局限','',
      '从原始种子与站立初值开始，只向 29 个关节执行器写入 ctrl。每个控制周期重演 10 个 2 ms 物理步。逐样本核对 qpos、qvel、腕位置、足底球位置、触地、全身质心、执行器力、柜门和拨杆状态、接触力、复电与事件时刻。根据门、杆接触及稳定保持条件独立复核供电锁存，并核对末段稳定、撤手判据和任务结果。控制器的结束标记仍来自原日志。','',
      f"逐回合末秒平均双足合力在体重的 {min(r['stat_bw'] for r in data):.5f}–{max(r['stat_bw'] for r in data):.5f} 倍之间。额外非足地面接触 {sum(r['nonfoot_contacts'] for r in data)} 条，额外设备接触 {sum(r['extra_contacts'] for r in data)} 条。动量增量与地面、设备和重力冲量之差最大为 {max(r['momentum_err_Ns'] for r in data):.4f} N·s 每 20 ms，含积分离散误差。",'',
      '1. 单足竖直力连续至少 80 ms 低于机重 2%，随后恢复到阈值，即记一次卸载并再着地。起始未承重与未完成的卸载不计。左右脚各四个球的中心平均作为足心，以最近的 20 ms 样本估计净位移和净空。低载可以仍有接触，不能等同真实腾空。','',
      '2. 末段从停车指令前 1 秒到首次触门，未触门时截至记录末尾。单脚净前移至少 6 cm 称为有效前进，保留前后错开的站姿。末次有效前进后再卸载单独计数。末段无短调整要求有有效前进，且末段每次摆脚净前移均达到 6 cm。该规则也会把主动侧移记为调整，不能据此判断所有调整都多余。','',
      '3. 落地后取末次有效着地起首个 20 ms 采样点及后续共 50 点。横摆为质心横向极差，回撤为此窗内最前位置至窗末的距离。动量来自 MuJoCo 骨盆子树速度与角动量，去除设备质量。体重用机器人质量乘各回合重力。承重占比按过去 20 ms 的左右竖直力求比，经 100 ms 居中均值平滑，额外往返为总变差减起末净变化绝对值。承重球心漂移按相邻帧连续承重超过机重 2% 的球心水平位移求足内均值，再累积并取两足平均，包含滚动。','',
      '4. 停车窗口横摆与原版一致，指令前 1 秒至后 1.2 秒，另列指令后 1.2 秒与落地对齐的固定窗口。双脚稳定承重要求两脚各大于机重 15% 且骨盆水平速度低于 0.075 m/s 连续 400 ms，从停车指令前 350 ms 起查找。抬腕为相对骨盆高度超过巡航中位数 5.5 cm 持续 200 ms，静止为 180 ms 平滑的骨盆速度低于 0.075 m/s 持续 300 ms，沿用 P2.0.1 的时间搜索范围。正提前量表示先抬腕。','',
      '5. 巡航区间是起步 1 秒后至停车指令前 0.75 秒。单支撑要求一足低于机重 2%，另一足超过 50%。质心相对双足足心中点偏向承重脚即算偏向承重侧。这些判据是仿真代理，不能替代真人主观自然度评分。真人动捕没有本场景的可靠力板数据，未混算其地面力。','',
      '完整数据见 [逐回合记录](trials.csv)、[足底事件](landings.csv)、[配对区间](paired.csv)、[文件摘要](manifest.json) 和 [重算说明](../README.md)。']
    if tags==['P20','P201','P202']:
        exception=[r for r in rows['P202'] if r['readjust']]
        if [r['seed'] for r in exception]==[2084114]:
            lines[4:4]=['**15/16 个常规回合在最后一次有效迈步后没有再做短调整。** 新版比 P2.0.1 更快进入稳定双支撑，落地后的横向动量和承重往返量也下降。仍有两点值得跟进。其一，新版落地后 1 秒的质心横摆仍大于 P2.0。其二，全程足滑代理高于两个旧版，不能据此认定滑动问题已经解决。','',
              '唯一例外是 2084114。右脚在 6.410 秒落地后，左脚于 7.022 至 7.198 秒再次卸载，前移 3.01 厘米，侧移 1.35 厘米，足底最低点的最大净空仅 6.07 毫米。该回合随后仍然完成了复电。','',
              '![留出回合的卸载、动量、稳定双支撑和足滑](outcomes.png)','']
    if (O/'challenge/trials.json').exists() and 'P202' in tags:
        challenge=read(O/'challenge/trials.json')
        lines+=['','## 追加工况','',
          '负对照期望保持断电，其未完成复电任务符合设计。困难工况和负对照只运行 P2.0.2，不进入三组均值。','',
          '|种子|分组|模式|复电|完成|跌倒|误复电|','|---|---|---|---|---|---|---|']
        for r in challenge:lines.append('|'+str(r['seed'])+'|'+r['group']+'|'+r['mode']+'|'+'|'.join('是' if r[k] else '否' for k in ['power','success','fall','false_on'])+'|')
    (D/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for tag in tags:print(tag,[(k,fmt(tag,k,m)) for k,z,m in FIELDS if k in ('success','clean_end','readjust','sway_cm','post_cm','resway_cm','excess_tv','residual_py_rms','position_cm','wrist_lead_s')])
if __name__=='__main__':report()
