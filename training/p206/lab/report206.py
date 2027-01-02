"""Pre-specified paired estimates, segment tables and confidence intervals."""
import numpy as np
import sys,math,csv
from pathlib import Path
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path.insert(0,str(T))
from p203.lab.run203 import write,read,table

from p204.lab.report204 import FIELDS as PRIOR, COUNT as OLD_COUNT, BIN as OLD_BIN, wilson
TAGS=['P205','plan','imit','P206']
NAMES=dict(P205='P2.0.5 支撑版',plan='落脚规划',imit='动捕模仿',P206='P2.0.6')
COUNT=OLD_COUNT|{'pre_gate_episode','late_l','late_r','before_gate','reloaded','small_all','terminal_narrow'}
BIN=OLD_BIN|{'reloaded','pre_gate_episode'}
FIELDS={
    'success':'复电并撤手稳站，例','arrival':'通过对位，例','fall':'跌倒，例','false_on':'误通电，例',
    'cruise_speed':'巡航前速，m/s','cruise_cm':'触地时前后脚距，cm','cadence_spm':'触地步频，步/分',
    'p10_gap_cm':'巡航脚距第 10 百分位，cm','short15':'巡航脚距低于 15 cm 的比例','short18':'巡航脚距低于 18 cm 的比例',
    'ss_ms':'单支撑期时长，ms','ss_fraction':'巡航单支撑占比','asym_cm':'左右触地脚距均值差的绝对值，cm',
    'clean_end':'末段无短调整，例','reloaded':'末次前进后再卸载，例','readjust':'末次前进后再卸载，次',
    'post_unload_ms':'末次前进后累计卸载，ms','small_all':'末段同脚前移小于 6 cm 的卸载，次',
    'terminal_narrow':'末段绝对触地脚距小于 9 cm，次',
    'late_l':'再卸载左脚，次','late_r':'再卸载右脚，次','before_gate':'停车后 0.60 秒前启动的再卸载，次',
    'pre_gate_episode':'停车后 0.60 秒前启动再卸载，例','extra_lat_cm':'末次前进后再卸载累计横移，cm',
    'lateral_speed_early':'停车后 0.15–0.40 秒骨盆横向速度峰值，m/s','lateral_dcm_early_cm':'同窗横向外推偏离峰值，cm',
    'last3_advance_cm':'末次有效前进前两次同脚摆动距离，cm','last2_advance_cm':'末次有效前进前一次同脚摆动距离，cm',
    'last1_advance_cm':'末次有效前进同脚摆动距离，cm','reverse_cm':'末次落地后 1 s 质心横向多走距离，cm',
    'sway_cm':'停车窗口质心横摆，cm','resway_cm':'末次前进落地后 1 s 质心横摆，cm',
    'max_recoil_cm':'落地后 1 s 质心最大回撤，cm','balance_lag_s':'停车指令到稳定承重，s','position_cm':'操作前水平误差，cm',
    'material_mm_m':'接触点滑移，mm/m','cruise_material_mm_m':'巡航接触点滑移，mm/m','slip_mm':'旧足滑代理，全程 mm',
    'settle_to_door_s':'停车指令至首次触门，s','door_impulse_Ns':'触门冲量，N·s','lever_impulse_Ns':'触杆冲量，N·s',
    **PRIOR
}

def pair_stats(rows):
    result=[];groups={k:{r['seed']:r for r in rows if r['tag']==k} for k in TAGS}
    for a,b in [('P205','P206'),('plan','P206'),('imit','P206'),('P205','plan'),('plan','imit'),('P205','imit')]:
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
                    boot=np.random.default_rng(206071).integers(0,n,size=(10000,n))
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


def factors(rows):
    # Symmetric decomposition of estimated step length. No counterfactual control claim.
    exact={k:{r['seed']:r for r in rows if r['tag']==k} for k in TAGS}
    results=[]
    for tag in TAGS[:3]:
        for i in sorted(set(exact[tag])&set(exact['P206'])):
            old,new=exact[tag][i],exact['P206'][i]
            if any(r.get(k) is None for r in (old,new) for k in ('cruise_speed','cadence_mean_spm')):continue
            va,vb=old['cruise_speed'],new['cruise_speed']
            fa,fb=old['cadence_mean_spm'],new['cadence_mean_spm']
            change=6000*(vb/fb-va/fa)
            speed=3000*(vb-va)*(1/fa+1/fb)
            cadence=3000*(vb+va)*(1/fb-1/fa)
            assert abs(change-speed-cadence)<1.e-8
            results.append(dict(seed=i,baseline=tag,old_speed=va,new_speed=vb,old_spm=fa,new_spm=fb,
                                delta_cm=change,speed_term_cm=speed,frequency_term_cm=cadence))
    return results


def task_stages(out,rows):
    # Post-hoc geometric diagnosis. Use independently verified qpos rather than the controller's error vector.
    result=[]
    for r in rows:
        if r['tag']!='P206':continue
        with np.load(T/r['path'],allow_pickle=False) as a:
            import json
            case=json.loads(str(a['scenario']))
            op=r['operation_start']
            if op is not None:
                point=a['qpos'][round(op/.02),:2]
                dx,dy=(point-np.array([case['dist'],case['side']]))*100
                assert abs(np.hypot(dx,dy)-r['position_cm'])<1e-9
            else:dx=dy=None
        if r['success']:stage='complete'
        elif r['power']:stage='powered'
        elif r['lever_contact'] is not None:stage='lever'
        elif r['door_contact'] is not None:stage='door'
        elif r['arrival']:stage='arrived'
        else:stage='approach'
        result.append(dict(seed=r['seed'],stage=stage,dx_cm=dx,dy_cm=dy,
                     **{k:r.get(k) for k in ['position_cm','entry_yaw_rad','entry_gap_cm','arrival','door_contact','lever_contact','power_on','power','stable','cleared','fall','success','duration','door_peak_N','lever_peak_N']}))
    if result:table(out/'stages.csv',result)
    return result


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
    if out.name=='holdout':subset=detail([r for r in rows if 2166100<=r['seed']<=2166115])
    write(out/'summary.json',dict(all_records=complete,paired_or_main=subset,physical_steps=n_phys,cmu=ref))
    if pairs:table(out/'paired.csv',pairs)
    title={'holdout':'常规留出集','extended':'长距离','paired':'四版本配对'}.get(out.name,out.name)
    lines=[f'# G1 步态复核 · {title}','',f"逐值复核 {len(rows)} 个回合，共 {n_phys:,} 步。按 2 ms 重积分，只施加日志中的 29 路执行器指令。",'',
           '[逐回合](trials.csv) · [触地](landings.csv) · [压力转移](rollover.csv) · [清单](manifest.json) · [口径](../README.md)','']
    if out.name=='holdout':
        from p206.lab.dashboard206 import build
        build(out)
        lines+=['[逐场景交互差值图](paired.html) · [P2.0.6 的 100 例统计](summary.json) · [压力中心逐例方向](pressure.csv)','']
    if out.name=='extended':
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
            lines+=['','## 新旧策略的同种子差值','','逐种子新减旧，报告均值与 95% 区间。成功率和再卸载比例为 0–1 的差。明确列出实测巡航速度差不超过 0.015 m/s 的匹配对数。主分析保留全部配对，事后速度筛选仅用于敏感性检查，见[完整配对表](paired.csv)。','']
            for tag in TAGS[:3]:
                matched=next((x['n'] for x in pairs if x['new']=='P206' and x['baseline']==tag and x['scope']=='matched' and x['metric']=='cruise_speed'),0)
                lines+=[f"- 相对 {NAMES[tag]} 的速度匹配为 {matched}/16。"]
            lines+=['','|指标|相对 P2.0.5|相对落脚规划|相对动捕模仿|','|---|---:|---:|---:|']
            for k in ['success','cruise_speed','cruise_cm','p10_gap_cm','short18','cadence_spm','ss_ms','asym_cm','sway_cm','resway_cm','reverse_cm','max_recoil_cm','reloaded','readjust','before_gate','extra_lat_cm','balance_lag_s','slip_mm','material_mm_m','cruise_material_mm_m','com_stop_jerk_rms','position_cm','lever_peak_N']:
                def fmt(tag):
                    z=next((z for z in pairs if z['new']=='P206' and z['baseline']==tag and z['scope']=='all' and z['metric']==k),None)
                    if not z:return '—'
                    if z['lo'] is None:return f"{z['mean_delta']:+.3f} (n=1)"
                    return f"{z['mean_delta']:+.3f} [{z['lo']:+.3f}, {z['hi']:+.3f}] (n={z['n']})"
                name={'success':'完成率差','reloaded':'再卸载率差'}.get(k,FIELDS[k])
                lines.append('|'+name+'|'+fmt('P205')+'|'+fmt('plan')+'|'+fmt('imit')+'|')
            z=factors(rows)
            if z:
                table(out/'factors.csv',z)
                lines+=['','## 步长变化来自哪里','','按实测巡航速度乘相邻异足着地的平均时间间隔估算前进步长。把两个版本的速度与时间间隔差分别乘以另一项的两版均值，得到精确相加的两项。该分解只描述运动学关系，不能证明因果。估计步长与落地时的前后脚距定义不同。见[逐对分解](factors.csv)。','','|相对版本|有效对数|估计步长差 cm|速度项 cm|步频项 cm|','|---|---:|---:|---:|---:|']
                for key in TAGS[:3]:
                    seq=[v for v in z if v['baseline']==key]
                    if seq:
                        lines.append('|'+NAMES[key]+'|'+str(len(seq))+'|'+ '|'.join(f'{np.mean([c[f] for c in seq]):+.3f}' for f in ['delta_cm','speed_term_cm','frequency_term_cm'])+'|')
            lines+=['','连续指标按种子配对重抽样 10,000 次，取均值差的百分位区间。二元事件使用两个不一致方向的 Wilson 区间，经 Bonferroni 合并。多指标结果仅用于探索。']
        lines+=['','## 真人参考','',f"CMU 08_04 原速 {ref['mps']:.3f} m/s，踝距峰值 / 腿长 {ref['ankle_ratio']:.3f}，踝距估算步频 {ref['ankle_spm']:.2f} 步/分，骨盆偏航 RMS {ref['pelvis_yaw_deg']:.2f}°，对侧腕踝相位差绝对值 {ref['arm_abs_deg']:.2f}°。该段没有实测地面力，速度和体型均与 G1 有别，未作人类等效性检验。"]
    stages=task_stages(out,rows)
    if stages:
        n=len(stages);errors=[v for v in stages if not v['success']]
        lines+=['','## P2.0.6 的操作衔接','',
            f"共 {n} 例，{sum(x['arrival'] for x in stages)} 例通过对位，{sum(x['door_contact'] is not None for x in stages)} 例触门，{sum(x['lever_contact'] is not None for x in stages)} 例触杆，{sum(x['power'] for x in stages)} 例复电，{n-len(errors)} 例完成撤手稳站。已复电但未完成的回合有 {sum(x['power'] for x in errors)} 例。详见[逐例阶段及误差](stages.csv)。"]
        if out.name=='holdout':
            lines+=['','下表在查看失败分布后按对位误差分层，只用于寻找下一轮验证方向。通过对位须同时满足位置、偏航、速度和倾斜约束。分层不构成新控制门槛。','','|操作开始时水平误差|回合|完成|跌倒|','|---|---:|---:|---:|']
            for title,low,high in [('小于 2 cm',0,2),('2 至不足 4 cm',2,4),('4 至不足 6 cm',4,6),('6 cm 及以上',6,999)]:
                segment=[x for x in stages if x['position_cm'] is not None and low<=x['position_cm']<high]
                if segment:lines.append(f"|{title}|{len(segment)}|{sum(x['success'] for x in segment)}|{sum(x['fall'] for x in segment)}|")
            diag=[x for x in errors if x['arrival'] and x['dy_cm'] is not None]
            if diag:
                def span(k):return f"{min(x[k] for x in diag):+.2f} 至 {max(x[k] for x in diag):+.2f}"
                peak=max(diag,key=lambda x:x['door_peak_N'])
                lines+=['',f"在通过对位但未完成的 {len(diag)} 例中，骨盆相对目标的横向误差为 {span('dy_cm')} cm，前后误差为 {span('dx_cm')} cm，偏航为 {span('entry_yaw_rad')} rad。最大触门峰值来自 {peak['seed']}，为 {peak['door_peak_N']:.2f} N。范围由已复算的骨盆轨迹提取，无法单独确定跌倒原因。"]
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
