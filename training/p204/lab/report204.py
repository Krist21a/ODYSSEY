"""Pre-specified paired estimates, segment tables and confidence intervals."""
import numpy as np
import sys,math,csv
from pathlib import Path
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path.insert(0,str(T))
from p203.lab.run203 import write,read,table

TAGS=['P203','plan','mocap','P204']
NAMES=dict(P203='冻结 P203',plan='规划',mocap='规划与动捕',P204='完整 P204')
FIELDS={
    'success':'复电并撤手稳站，例','arrival':'通过对位，例','fall':'跌倒，例','false_on':'误通电，例',
    'clean_end':'末段无短调整，例','readjust':'末次前进后再卸载，次','stagger5':'操作全程错步 ≥5 cm，例',
    'cruise_speed':'巡航前速，m/s','fixed_mps':'固定路段前速，m/s','cruise_cm':'触地时前后脚距，cm',
    'norm_step':'触地脚距 / 腿长','ankle_advance_cm':'速度除以步频所得前进步长，cm','stride_dx_cm':'同脚摆动前移，cm',
    'cadence_spm':'着地步频，步/分','clearance_mm':'摆脚最低点离地峰值，mm',
    'cruise_double':'巡航双支撑占比','support_shift_cm':'单支撑质心向支撑侧偏移，cm',
    'balance_lag_s':'停车指令到稳定承重，s','sway_cm':'停车窗口质心横摆，cm','resway_cm':'末次前进落地后 1 s 质心横摆，cm',
    'max_recoil_cm':'落地后 1 s 质心最大回撤，cm','com_stop_jerk_rms':'停车质心急动度 RMS，m/s³',
    'position_cm':'操作前水平误差，cm','entry_gap_cm':'操作前错步间距，cm',
    'wrist_lead_s':'抬腕领先停稳，s','wrist_overlap_s':'抬腕与行进重叠，s',
    'work_lean_deg':'操作最大前倾相对静姿，°','work_return_deg':'操作最大前倾至末姿回正，°',
    'slip_mm':'旧足滑代理，全程 mm','proxy_mm_m':'旧足滑代理，mm/m','material_mm':'接触点滑移，全程 mm',
    'material_mm_m':'接触点滑移，mm/m','cruise_material_mm_m':'接触点滑移，巡航 mm/m',
    'pre_material_mm':'停车前段滑移，mm','stop_material_mm':'停车窗口滑移，mm','post_material_mm':'停车后段滑移，mm',
    'cruise_toe_share':'巡航前掌冲量占比','cop_initial':'支撑初段前掌占比','cop_mid':'支撑中段前掌占比',
    'cop_terminal':'支撑末段前掌占比','cop_advance_cm':'支撑初段到末段压力中心推进，cm',
    'cop_heelstrike':'初段前掌占比 <0.4 的支撑比例','cop_toeoff':'末段前掌占比 >0.6 的支撑比例',
    'cop_forward':'初中末三段前掌占比顺序上升的支撑比例','cop_reversal_cm':'初段向中段压力中心后撤正部，cm',
    'grf_peak_bw':'全程峰值垂直力 / 体重','grf_rise_bw_s':'垂直力最大上升率，体重/s',
    'ankle_ratio':'踝距峰值 / 腿长','ankle_spm':'踝距估算步频，步/分','arm_abs_deg':'对侧腕踝相位差绝对值，°',
    'pelvis_yaw_deg':'去趋势骨盆偏航 RMS，°','arm_span_ratio':'双腕前后差 RMS / 腿长','cross_r':'对侧腕踝相关系数',
    'energy_abs_J_m':'巡航绝对机械功，J/m','joint_jerk_rms':'巡航关节急动度 RMS，rad/s³',
    'lever_peak_N':'掌缘触杆峰值，N','door_peak_N':'掌缘触门峰值，N','nonfoot_contacts':'非足接地记录，条','extra_contacts':'非指定柜体接触记录，条',
    'step_control_ms_p99':'单回合控制计算 P99，ms','step_control_over20':'控制计算超 20 ms，次',
    'elapsed_ms_p99':'单回合含仿真循环 P99，ms','elapsed_over20':'含仿真循环超 20 ms，次','command_count':'控制周期总数'
}
COUNT={'success','arrival','fall','false_on','clean_end','readjust','stagger5','step_control_over20','elapsed_over20','command_count','nonfoot_contacts','extra_contacts'}
BIN={'success','arrival','fall','false_on','clean_end','stagger5'}


def wilson(k,n,z=1.95996398454):
    p=k/n
    d=1+z*z/n
    mid=(p+z*z/(2*n))/d
    h=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/d
    return max(0,mid-h),min(1,mid+h)


def pair_stats(rows):
    result=[];groups={k:{r['seed']:r for r in rows if r['tag']==k} for k in TAGS}
    for a,b in [('P203','plan'),('P203','mocap'),('P203','P204'),('plan','mocap'),('mocap','P204')]:
        ids=sorted(set(groups[a])&set(groups[b]))
        if not ids:continue
        pairs=[(groups[a][i],groups[b][i]) for i in ids]
        for mode in ['all','matched']:
            keep=[(p,q) for p,q in pairs if mode=='all' or (p.get('cruise_speed') is not None and q.get('cruise_speed') is not None and abs(p['cruise_speed']-q['cruise_speed'])<=.015)]
            for k in FIELDS:
                seq=[(p[k],q[k]) for p,q in keep if p.get(k) is not None and q.get(k) is not None]
                n=len(seq)
                if n==0:continue
                x,y=np.array(seq,dtype=float).T
                diff=y-x
                higher=int(np.sum(diff>0));lower=int(np.sum(diff<0))
                if k in BIN:
                    # Marginal discordance intervals at 97.5% each, combined by Bonferroni.
                    # Avoid a misleading [0,0] bootstrap interval if every trial succeeds.
                    ib=wilson(higher,n,2.241402727605);ia=wilson(lower,n,2.241402727605)
                    lo,hi=ib[0]-ia[1],ib[1]-ia[0]
                    kind='paired discordance Wilson Bonferroni'
                elif n>=2:
                    boot=np.random.default_rng(204071).integers(0,n,size=(10000,n))
                    lo,hi=np.quantile(diff[boot].mean(1),(.025,.975))
                    kind='paired bootstrap percentile'
                else:lo=hi=None;kind='insufficient pairs'
                result.append(dict(new=b,baseline=a,scope=mode,metric=k,eligible=len(keep),n=n,
                                   old_mean=x.mean(),new_mean=y.mean(),mean_delta=diff.mean(),lo=lo,hi=hi,method=kind,lower=lower,higher=higher))
    return result


def detail(rows):
    out={}
    for tag in TAGS:
        group=[r for r in rows if r['tag']==tag]
        if not group:continue
        v=dict(n=len(group),wilson95=wilson(sum(r['success'] for r in group),len(group)))
        for k in FIELDS:
            a=np.array([float(r[k]) for r in group if r.get(k) is not None])
            if len(a):
                v[k]=dict(n=len(a),median=np.median(a),mean=a.mean(),total=a.sum(),p95=np.percentile(a,95))
        out[tag]=v
    return out


def show(v,key):
    if key not in v:return '—'
    item=v[key]
    fmt=f"{int(item['total'])}" if key in COUNT else f"{item['median']:.3f}"
    return fmt if item['n']==v['n'] else fmt+f" (n={item['n']})"


def report(out,rows,ref):
    labels={}
    with (out/'rollover.csv').open(encoding='utf-8-sig') as f:
        for v in csv.DictReader(f):
            a,b,c=[float(v[k]) for k in ['initial','mid','terminal']]
            labels.setdefault((int(v['seed']),v['tag']),[]).append([a<=b<=c,17.*max(0,a-b)])
    derived=[]
    for r in rows:
        k=(r['seed'],r['tag'])
        if k in labels:
            r['cop_forward'],r['cop_reversal_cm']=np.mean(labels[k],axis=0)
            derived.append(dict(seed=r['seed'],tag=r['tag'],n=len(labels[k]),cop_forward=r['cop_forward'],cop_reversal_cm=r['cop_reversal_cm']))
    if derived:table(out/'pressure.csv',derived)
    n_phys=sum(r['verified_substeps'] for r in rows)
    complete=detail(rows);pairs=pair_stats(rows)
    subset=complete
    if out.name=='holdout':subset=detail([r for r in rows if 2144100<=r['seed']<=2144115])
    write(out/'summary.json',dict(all_records=complete,paired_or_main=subset,physical_steps=n_phys,cmu=ref))
    if pairs and out.name not in ('diagnostic','rediagnose'):table(out/'paired.csv',pairs)
    title={'holdout':'常规留出集','legacy':'历史 16 例复算','diagnostic':'旧版异常诊断','extended':'长距离与变速','paired':'四版本配对','rediagnose':'旧异常复测'}.get(out.name,out.name)
    lines=[f'# G1 步态复核 · {title}','',f"逐值复核 {len(rows)} 个回合，共 {n_phys:,} 步。按 2 ms 重积分，只施加日志中的 29 路执行器指令。",'',
           '[逐回合](trials.csv) · [触地](landings.csv) · [压力转移](rollover.csv) · [清单](manifest.json) · [口径](../README.md)','']
    if out.name=='holdout':
        from p204.lab.dashboard204 import build
        build(out)
        lines+=['[逐场景交互差值图](paired.html) · [完整策略 100 例统计](summary.json) · [压力中心逐例方向](pressure.csv)','']
    if out.name in ('diagnostic','rediagnose'):
        lines+=['|种子|版本|偏航 rad|对位误差 cm|末步再次卸载，次|通过对位|复电稳站|','|---|---|---:|---:|---:|---|---|']
        for r in rows:
            def val(k):return f'{r[k]:.3f}' if r.get(k) is not None else '—'
            lines.append('|'+ '|'.join(map(str,[r['seed'],r['tag'],val('entry_yaw_rad'),val('position_cm'),r.get('readjust','—'),int(r['arrival']),int(r['success'])]))+'|')
        lines+=['','两个已知异常分别来自常规与长距离场景，单例结果只用于诊断。']
    elif out.name=='extended':
        lines+=['|种子|距离 m|请求 m/s|实测 m/s|根净前移 m|触地脚距 cm|复电稳站|跌倒|','|---|---:|---:|---:|---:|---:|---|---|']
        for r in rows:
            c=read(out/'manifest.json')['cases'][str(r['seed'])]
            def val(k):return f'{r[k]:.3f}' if r.get(k) is not None else '—'
            lines.append('|'+ '|'.join(map(str,[r['seed'],c['dist'],c.get('request','—'),val('cruise_speed'),val('net_m'),val('cruise_cm'),int(r['success']),int(r['fall'])]))+'|')
    else:
        for key,v in complete.items():
            lo,hi=v['wilson95']
            lines.append(f"- {NAMES[key]} 完成 {int(v['success']['total'])}/{v['n']}，Wilson 95% 区间 {lo:.1%} 至 {hi:.1%}。")
        if pairs:
            lines+=['','## 同种子对照','','以下仅含配对工况。连续指标为回合中位数，例、条、次和周期总数按合计。缺失项标出有效样本数。','']
        else:lines+=['','连续指标为回合中位数，例、条、次和周期数按合计。','']
        lines+=['|指标|'+'|'.join(f'{NAMES[k]} ({v["n"]})' for k,v in subset.items())+'|','|---|'+'---:|'*len(subset)]
        for key,label in FIELDS.items():lines.append('|'+label+'|'+'|'.join(show(v,key) for v in subset.values())+'|')
        if pairs:
            lines+=['','## 完整策略相对冻结基线的配对差','','下表报告逐种子新减旧的均值和 95% 区间。实测巡航速度差不超过 0.015 m/s 的对子另列。匹配使用事后实测速度，仅作敏感性分析。其他对照和样本数见[配对表](paired.csv)。','',
                    '|指标|全部配对|速度匹配|','|---|---:|---:|']
            for k in ['success','cruise_speed','cruise_cm','cadence_spm','slip_mm','material_mm_m','cruise_material_mm_m','cop_advance_cm','balance_lag_s','readjust','com_stop_jerk_rms','position_cm','lever_peak_N']:
                def fmt(scope):
                    z=next((z for z in pairs if z['new']=='P204' and z['baseline']=='P203' and z['scope']==scope and z['metric']==k),None)
                    if not z:return '—'
                    if z['lo'] is None:return f"{z['mean_delta']:+.3f} (n=1)"
                    return f"{z['mean_delta']:+.3f} [{z['lo']:+.3f}, {z['hi']:+.3f}] (n={z['n']})"
                lines.append('|'+('完成率差，比例' if k=='success' else FIELDS[k])+'|'+fmt('all')+'|'+fmt('matched')+'|')
            lines+=['','连续指标按种子配对重抽样 10,000 次，取均值差的百分位区间。二元事件使用两个不一致方向的 Wilson 区间，经 Bonferroni 合并。多指标结果仅用于探索。']
        lines+=['','## 真人参考','',f"CMU 08_04 原速 {ref['mps']:.3f} m/s，踝距峰值 / 腿长 {ref['ankle_ratio']:.3f}，踝距估算步频 {ref['ankle_spm']:.2f} 步/分，骨盆偏航 RMS {ref['pelvis_yaw_deg']:.2f}°，对侧腕踝相位差绝对值 {ref['arm_abs_deg']:.2f}°。该段没有实测地面力，速度和体型均与 G1 有别，未作人类等效性检验。"]
    failed=[r for r in rows if not r['success']]
    if failed:
        lines+=['','## 未完成的回合','']
        for r in failed:
            flags='、'.join(name for k,name in [('arrival','通过对位'),('power','复电'),('cleared','撤手净空'),('stable','末态稳定')] if not r[k]) or '完整时序'
            lines.append(f"- {r['seed']} · {r['tag']} 缺失 {flags}，跌倒 {int(r['fall'])}。")
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    for arg in sys.argv[1:]:
        out=O/arg
        report(out,read(out/'trials.json'),read(out/'manifest.json')['reference'])
