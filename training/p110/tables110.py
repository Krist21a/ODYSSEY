"""Paired counts on the fixed scenario manifest, with failed trials retained."""
from common110 import *
from assess110 import checkseal
from collections import Counter
COUNT={'alive':'未跌倒','precise':'精准停车','done':'完成且位置偏差 ≤20 cm、航向偏差 ≤0.35 rad','recovered':'确认恢复平衡','step_adjusted':'有调整落点证据','step_recovered':'调整落点且恢复平衡','resumed':'恢复且继续行走及适用手势','post_cue_pass':'动作窗口手势跟踪达标','same_cue_resumed':'继续走且接续受推时同一手势','step_resumed':'调整落点、恢复并继续任务'}
FIELDS={'mean_forward_mps':'实际前进速度 (m/s)','advance_cm':'步长 (cm)','cadence':'步频 (步/分)','short_fraction':'碎步比例','com_transfer_cm':'向支撑脚方向质心偏移 (cm)','correct_side':'质心位于支撑侧的比例','switch_jerk':'手势切换全身角加加速度 RMS (rad/s³)','peak_deg':'机身峰值倾角 (°)','slip_mm':'累计足滑 (mm)','error_cm':'停车误差 (cm)','post_pose_deg':'恢复窗口腰臂姿态 RMSE (°)','post_progress':'顺指令方向进度比','post_com_error_mps':'恢复窗口平均速度误差 (m/s)'}
NAMES=['P1.8','P1.9','P1.10']
def fmt(a):return '—' if a is None else ('%.3f'%a if abs(a)<1 else '%.2f'%a)
def mdtable(lines,head,rows):
    for items in [head,['---']*len(head),*rows]:lines.append('| '+' | '.join(str(k) for k in items)+' |')
    lines.append('')
def test(x,y,rng):
    dx=np.array(y,dtype=float)-np.array(x)
    ci=np.percentile(rng.choice(dx,(5000,len(dx))).mean(1),[2.5,97.5])
    gain=int((dx>0).sum());loss=int((dx<0).sum());n=gain+loss
    p=min(1.,2*sum(math.comb(n,k) for k in range(1+min(gain,loss)))/(2**n))
    return [gain,loss,dx.mean(),ci,p]
def snapshot():
    checkseal()
    rows=load(TEST/'episodes.json')
    assert len(rows)==603
    groups=[rows[j:j+3] for j in range(0,len(rows),3)]
    assert all(len({r['seed'] for r in group})==1 and [r['family'] for r in group]==list(FAMILIES) for group in groups)
    out={};report=['# P1.10 逐项配对结果','',
        '每一行均以场景为单位。每组先固定初态、接触摩擦、外力、速度与手势计划，再依次执行三版控制器。含外力场景另跑每个控制器自己的无推回合。恢复和动作延续的判定见[配对规范](diagnostics/README.md)。',
        '','受推动作的主要证据取自 120 个新场景。历史 48 组、旧片案例只作回归。连续量仅在三版全部未跌倒且都有有效读数的相同场景上取各自中位数。二值计数保留跌倒，分母排除指令不适用或反事实不可比的场景。','','[全部 603 条主回合](run/eval/episodes.csv) · [含控制器决策详情的 JSON](run/eval/episodes.json) · [场景清单](run/eval/specs.json)','']
    rng=np.random.default_rng(111028)
    for name,label in [('new','独立受推测试'),('walking','行走中受推'),('continuation','同一手势持续期间受推'),('braking','刹车阶段受推'),('straight','无推直行'),('chain','无推多动作'),('challenge','上一轮受推回归'),('example','旧片案例 2884501')]:
        gg=[g for g in groups if g[0]['suite']==name or (g[0]['suite']=='new' and ((name=='continuation' and g[0]['category']=='continue') or (name=='walking' and g[0]['category']!='brake') or (name=='braking' and g[0]['category']=='brake')))]
        a=out[name]=dict(n=len(gg),counts={},paired={},stats={},conditional={})
        report+=['## '+label+f'（{len(gg)} 组）','']
        counts=[];paired=[];meds=[];conditional=[]
        for field,txt in COUNT.items():
            valid=[g for g in gg if all(x.get(field)!=None for x in g)]
            if not valid:continue
            v=np.asarray([[x[field] for x in g] for g in valid],int)
            a['counts'][field]=[len(valid),*v.sum(0).tolist()]
            counts.append([txt,len(valid),*v.sum(0)])
            if name in ('new','walking','challenge') and field in ('alive','precise','recovered','step_recovered','resumed','step_resumed','same_cue_resumed'):
                for i in (1,0):
                    up,down,d,ci,p=test(v[:,i],v[:,2],rng)
                    a['paired'][field+'_'+FAMILIES[i]]=dict(n=len(valid),gain=up,loss=down,delta=d,ci=ci,p=p)
                    paired.append([txt,NAMES[i],up,down,'%+.1f'%(100*d),'[%+.1f, %+.1f]'%tuple(100*ci),'%.4g'%p])
        mdtable(report,['任务','分母']+NAMES,counts)
        if paired:
            report+=['下表对比 P1.10 与各基线。增减按同一场景从失败到成功或相反计数。百分点差采用场景配对自助法 5,000 次，末列是双侧精确 McNemar 检验的未校正 p 值，仅作探索。区间仅反映该批场景抽样，未覆盖重训方差。','']
            mdtable(report,['判据','基线','新增通过','丢失通过','差值 (百分点)','95% 区间','p'],paired)
        for field,txt in FIELDS.items():
            valid=[g for g in gg if all(x['alive'] and x.get(field)!=None for x in g)]
            if valid:
                v=np.median([[x[field] for x in g] for g in valid],axis=0)
                a['stats'][field]=[len(valid),*v]
                meds.append([txt,len(valid),*map(fmt,v)])
        if meds:mdtable(report,['共同存活配对中位数','样本']+NAMES,meds)
        for field,txt in [('recovery_s','确认恢复时间，自外力结束 (s)'),('step_delay_s','有调整证据的落脚延迟，自受推开始 (s)'),('step_world_cm','该脚沿推力方向的落点差 (cm)')]:
            vals=[[g[i][field] for g in gg if g[i].get(field)!=None] for i in range(3)]
            if any(vals):
                a['conditional'][field]=[[len(x),np.median(x) if x else None] for x in vals]
                conditional.append([txt,*[fmt(np.median(x))+' (n='+str(len(x))+')' if x else '—' for x in vals]])
        if conditional:
            report+=['以下各列只描述各自出现该事件的回合，样本不同。未确认恢复与跌倒不计为零秒。','']
            mdtable(report,['条件中位数']+NAMES,conditional)
        print(name,a['counts'])
    plan=[v for x in rows if x['family']=='p110' for v in x.get('plan_times',[])]
    clean=[g for g in groups if 'twin_hash' not in g[1]]
    twin=[g for g in groups if 'twin_hash' in g[1]]
    out['audit']=dict(no_push_matches=sum(g[1]['hash']==g[2]['hash'] for g in clean),n_clean=len(clean),
        twin_matches=sum(g[1]['twin_hash']==g[2]['twin_hash'] for g in twin),n_twins=len(twin),
        plans=len(plan),plan_ms_q50_q95=np.percentile(plan,[50,95]),unforced_plans=sum(g[2].get('twin_plans',0) or 0 for g in twin)+sum(g[2]['plans'] for g in clean),modes=dict(Counter(s for g in groups for s in g[2]['skills'])))
    print(out['audit'])
    report+=['## 一致性及计算成本','', '~~~json',json.dumps(out['audit'],indent=2,default=lambda a:a.tolist()),'~~~','',
        '一致性散列涵盖 qpos、qvel 和最终控制目标。耗时是并行评测时的墙钟时间，包含同机争用。规划延迟没有注入物理时钟，无法据此推断实机时序表现。']
    save(TEST/'summary.json',out)
    (HOME/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf8')
if __name__=='__main__':snapshot()
