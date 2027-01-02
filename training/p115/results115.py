"""Rebuild statistical summaries directly from scored, paired episodes. No simulator, no camera."""
from pathlib import Path
from collections import Counter
import json, numpy as np
D=Path(__file__).resolve().parent
R=D/'run'
E=R/'eval'
def read(path): return json.loads(path.read_text(encoding='utf8'))
def fmt(x,p=2): return '—' if x is None else f'{x:.{p}f}'
def median(xs):
    good=[x for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(good)) if good else None
def circular(xs):
    xs=np.array([x for x in xs if x is not None])
    if not len(xs):return None
    center=np.angle(np.exp(2j*np.pi*xs).mean())/(2*np.pi)
    return float((np.median((xs-center+.5)%1-.5)+center)%1.)
names=dict(p113='P1.13',transfer='P1.13 步态',p115='P1.15 工作',advance='P1.15 高速')
groups=dict(slow='0.220',cruise='0.345',fast='0.405',brisk='0.470',approach='工作路线',turn_stop='转停再转',push='受推',human_speed='1.057',low_g='低重力')
metrics=('speed_mps speed_bias_mps step_cm_cycle step_L spm double_support slip_mm_m clearance_cm jerk_rad_s3 '
         'arm_leg_cycles root_phase pelvis_phase trunk_phase arm_phase root_pp_L ankle_width_L settle_s '
         'com_pp_cm error_cm yaw_deg arm_span_deg peak_deg shape_L_shoulder_swing_rad shape_root_mid_y_L '
         'shape_shoulder_hip_yaw_rad shape_hip_yaw_rad shape_L_knee_rad shape_L_foot_pitch_rad').split()
def aggregate(rows):
    good=[r for r in rows if r['alive']]
    agg=dict(n=len(rows),alive=len(good),falls=len(rows)-len(good),reasons=dict(Counter(r['reason'] for r in rows)),
        precise=sum(r['precise'] for r in rows),cycles=sum(r['cycles'] for r in good),
        cycle_n=sum(r['cycles']>0 for r in good),steps=sum(r['steps'] for r in rows),
        p99_ms=median(r['p99_ms'] for r in rows),worst_p99_ms=max(r['p99_ms'] for r in rows),
        max_ms=max(r['max_ms'] for r in rows),overtime=sum(r['overtime'] for r in rows))
    for k in metrics:
        f=circular if k.endswith(('_phase','_cycles')) else median
        agg[k]=f([r.get(k) for r in good])
    if rows[0]['group']=='push':
        agg['adjusted']=sum(int(r['step_adjusted'] or 0) for r in rows)
        agg['resumed']=sum(int(r['step_resumed'] or 0) for r in rows)
        agg['eligible']=sum(r['step_resumed'] is not None for r in rows)
        agg['actions']=dict(Counter(r.get('step_kind') or 'none' for r in rows))
        for k in ['step_delay_s','recovery_s']:
            values=[r.get(k) for r in rows if r.get(k) is not None]
            agg[k]=median(values);agg[k+'_n']=len(values)
    return agg
def main():
    episodes=read(E/'episodes.json')+read(E/'approach.json')
    assert len(episodes)==200
    indexed={}
    for g in groups:
        buckets={tag:[r for r in episodes if r['group']==g and r['tag']==tag] for tag in names}
        def pairing(rows):return [(r['seed'],r['mu'],r['command'],r['g']) for r in rows]
        assert all(pairing(rows)==pairing(buckets['p113']) for rows in buckets.values())
        indexed[g]={tag:aggregate(rows) for tag,rows in buckets.items()}
    rep=read(E/'baseline.json');assert len(rep)==24
    baseline={}
    for i in range(2):
        q=[r for r in rep if r['id']==i]
        baseline[i]=dict(trials=len(q),step_cm=100*median(r['step_m'] for r in q),speed=median(r['speed'] for r in q),cadence=median(r['cadence'] for r in q),precise=sum(r['precise'] for r in q))
    train={}
    for name in ('pilot','advance'):
        hist=read(R/(name+'.json'));dev=read(R/(name+'_dev.json'))
        with np.load(R/(name+'.npz')) as z:
            rows=[r for h in hist for r in h['rows']]
            assert sum(r['n'] for r in rows)==z['steps'] and len(rows)==z['episodes'] and len(hist)==z['epoch']
            assert not set(r['seed'] for r in rows+dev['rows']).intersection(r['seed'] for r in episodes)
            train[name]=dict(steps=int(z['steps']),episodes=len(rows),dev_episodes=len(dev['rows']),updates=len(hist),seed=int(z['seed']),choice=dev['choice'],param_count=len(z['mu']))
    report=dict(training=train,baseline=baseline,physical_trials=len(episodes),unforced_twins=sum('twin_hash' in r for r in episodes),control_steps=sum(r['steps'] for r in episodes),overruns=sum(r['overtime'] for r in episodes),groups=indexed)
    ext=read(E/'continuation/episodes.json')
    assert len(ext)==24 and not {r['seed'] for r in ext}.intersection(r['seed'] for r in episodes)
    report['post_hoc_continuation']={tag:aggregate([r for r in ext if r['tag']==tag]) for tag in names}
    (E/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    a=read(E/'heldout.json')
    cmu=a['cycle_medians'];h=a['kinematic_signals']
    lines=['# P1.15　配对仿真实测','',
        '表中的 P1.15 工作版用于 FIRST LIGHT。高速版另做补充测试，不用于正片。步态视频使用各测试的第一条配对轨迹，表格统计全部回合。','',
        '## 训练与复现','',
        '|策略|参数量|更新|训练回合|控制步|开发回合|入选索引|','|---|---:|---:|---:|---:|---:|---:|']
    for k,v in train.items():lines.append('|'+k+'|'+'|'.join(str(v[z]) for z in ('param_count','updates','episodes','steps','dev_episodes','choice'))+'|')
    lines+=['',f"重跑原始 P1.13 记录，逐条核对了 {len(rep)} 份轨迹指纹。原版和步态版的原协议中位步长分别为 {baseline[0]['step_cm']:.2f} cm、{baseline[1]['step_cm']:.2f} cm。以下采用新场景与独立种子。",'',
        f"共 {len(episodes)} 回合，含 {report['control_steps']:,} 个控制周期，另跑 {report['unforced_twins']} 个无推力孪生回合。共 {report['overruns']} 次控制调用超过 20 ms。计时包括指令预览与控制计算，不含仿真和渲染。",'',
        '## 稳定、跟速与停车','',
        '速度和误差均用存活回合中位数，跌倒、精停和超时计入全部回合。Δv 为实测减指令，单位 m/s。P99 为单回合控制耗时的第 99 百分位，列出组内中位与最差，单位 ms。','',
        '|指令或测试|控制器|回合|跌倒|精停|速度|Δv|位置 cm|朝向 °|停稳 s|P99|最差 P99|超时|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def rows():
        for g,policies in indexed.items():
            for tag,r in policies.items():yield '|'+groups[g]+'|'+names[tag]+'|',r
    for l,r in rows():
        keys=['speed_mps','speed_bias_mps','error_cm','yaw_deg','settle_s','p99_ms','worst_p99_ms']
        lines.append(l+f"{r['n']}|{r['falls']}|{r['precise']}|"+'|'.join(fmt(r[k],3 if k in keys[:2] else 2) for k in keys)+f"|{r['overtime']}|")
    lines+=['','## 步态几何与关节运动','',
        '完整周期按实测左右踝前后分离峰值划分。有效回合指有完整周期的存活回合。L 为髋至膝至踝的骨段总长。双支撑列为占比。足滑单位 mm/m，净空和步长为 cm，急动度为 rad/s³。','',
        '|指令或测试|控制器|有效回合|周期|步长|步长/L|步/分|双支撑|足滑|净空|急动度|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        f"|1.057|CMU 08_04|1|2|{100*cmu['advance_per_step_m']:.2f}|{cmu['advance_per_step_L']:.3f}|{cmu['step_rate_spm']:.1f}|{cmu['double_support_kinematic']:.3f}*|—|{a['clearance_cm']:.2f}*|—|"]
    for l,r in rows():
        items=[('step_cm_cycle',2),('step_L',3),('spm',1),('double_support',3),('slip_mm_m',1),('clearance_cm',2),('jerk_rad_s3',1)]
        lines.append(l+f"{r['cycle_n']}|{r['cycles']}|"+'|'.join(fmt(r[k],p) for k,p in items)+'|')
    lines+=['','带 * 的真人数据按虚拟足底和运动阈值估计。机器人使用实际接触和最低足垫高度，二者不可视为同一传感器。','',
        '## 全身协调','',
        '前五列为周期相位，左踝领先峰对齐 0.25 周，右踝领先峰对齐 0.75 周。躯干为肩相对髋的扭转。臂腿差为左臂前摆峰减左踝领先信号的基频峰。最后两列为周期平均曲线的左右重心转移代理和踝间宽度。','',
        '|指令或测试|控制器|侧移|骨盆|躯干|左臂|臂腿差|侧移峰峰值/L|踝宽/L|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for l,r in [('|1.057|CMU 08_04|',h),*rows()]:
        keys=['root_phase','pelvis_phase','trunk_phase','arm_phase','arm_leg_cycles','root_pp_L','ankle_width_L']
        lines.append(l+'|'.join(fmt(r[k],3) for k in keys)+'|')
    lines+=['','## 受推与失败轨迹','',
        '对每个受推试验，以同一控制器、种子和路线无推重跑。以下时间是可检测事件的中位延迟和恢复时间，括号内为有效次数。未检测到事件时不填零。','',
        '|策略|受推|调整落脚|调整后复行通过|首步延迟 s|恢复 s|','|---|---:|---:|---:|---:|---:|']
    for key,r in indexed['push'].items():
        lines.append(f"|{names[key]}|{r['n']}|{r['adjusted']}|{r['resumed']} / {r['eligible']}|{fmt(r['step_delay_s'])} ({r['step_delay_s_n']})|{fmt(r['recovery_s'])} ({r['recovery_s_n']})|")
    lines+=['','原测试只有 1 条路线满足推力结束后 2.6 秒仍有前进指令的复行观察窗。其余 5 条在窗口结束前已要求停车，未计入复行分母。','',
        '### 追加的连续行走测试','',
        '用新种子延长行走段，冻结模型、扰动次序与方向。24 个追加回合各有一个无推孪生，不并入上方主测试。复行必须满足落脚调整、恢复稳定、持续前进、双脚交替和航向要求。','',
        '|策略|受推|调整落脚|调整后复行通过|恢复 s|跌倒|精停|','|---|---:|---:|---:|---:|---:|---:|']
    for key,r in report['post_hoc_continuation'].items():
        lines.append(f"|{names[key]}|{r['n']}|{r['adjusted']}|{r['resumed']} / {r['eligible']}|{fmt(r['recovery_s'])} ({r['recovery_s_n']})|{r['falls']}|{r['precise']}|")
    lines+=['','下表列出全部跌倒。未跌倒但没有精停的原因见 [episode 记录](run/eval/episodes.json)。','',
        '|测试|控制器|种子与轨迹|终止时间 s|','|---|---|---|---:|']
    for r in episodes+ext:
        if r['alive']:continue
        group,path=('追加受推','continuation/') if r in ext else (groups[r['group']],'')
        lines.append(f"|{group}|{names[r['tag']]}|[{r['seed']}](run/eval/{path}traces/{r['trace']})|{r['duration']:.2f}|")
    lines+=['','[协议与解读](README.md)　[统计数据](run/eval/summary.json)　[原速双视角回放](film/Gait115.mp4)']
    (D/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print({k:v for k,v in report.items() if k not in ('groups','post_hoc_continuation')})
if __name__=='__main__':main()
