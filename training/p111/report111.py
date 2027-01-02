"""Build tables from frozen episodes without rerunning dynamics."""
from core111 import *
from eval111 import seal
from summary111 import comparison
from collections import Counter
def build():
    seal()
    dd=load(DEST/'summary.json');result=[];add=result.append
    def table(names,rows):
        add('| '+' | '.join(names)+' |')
        add('|:--|'+'--:|'*(len(names)-1))
        for r in rows:add('| '+' | '.join(str(x) for x in r)+' |')
        add('')
    add('# P1.11 实验明细\n')
    add('主测试每个种子都使用相同初态、地面、指令和外力。计数列为成功次数，N 为实际可评回合数，保留跌倒。每组内部配对。不同子集可能重叠。\n')
    labels={'alive':'未跌倒','recovered':'恢复重心','precise':'精停','done':'完成任务','step_adjusted':'检测到调脚','step_recovered':'调脚并恢复','resumed':'继续原任务','same_cue_resumed':'延续同手势和行走','step_resumed':'调脚并继续原任务','post_cue_pass':'后续手势通过'}
    for key,name in [('new','新增单次受推'),('moving','其中受推后仍要求行走'),('same','其中持续同一手势'),('braking','其中刹停期受推'),('straight','新增无推直行'),('continuous','新增无推连续动作'),('regression','旧版 120 个受推场景回归'),('ablation','新增单次受推的分项对照')]:
        add('## '+name+'\n')
        titles=['P1.9','P1.10','P1.11'] if key!='ablation' else ['仅蒸馏','另加腰部响应','全身协调']
        a=dd[key]
        table(['指标','N',*titles],[[labels[k],*a['counts'][k]] for k in labels if k in a['counts']])
        if key=='new':
            add('按同一场景计算 P1.11 减对照版的成功率差。区间按种子配对重采样 5,000 次，取 2.5 和 97.5 百分位。表中差值与区间的单位均为百分点。双侧精确检验仅基于不一致的配对，未作多重校正。\n')
            def change(d):
                a,b=d['ci95']
                return [d['pairs'],d['gains'],d['losses'],f"{100*d['diff']:+.1f}",f'{100*a:+.1f} 至 {100*b:+.1f}',f"{d['unadjusted_p']:.4g}"]
            table(['指标 / 对照','N','新增成功','新增失败','差值','95% 区间','p'],[[labels[k]+' / '+name,*change(a['delta'][k][base])] for k in ('alive','precise','recovered','resumed','step_resumed','same_cue_resumed') for base,name in [('p19','P1.9'),('p110','P1.10')]])
        if key in ('new','ablation','straight','continuous'):
            terms={'roll_open_deg':'双肩最大额外外展 °','early_arm_deg':'早期双臂 RMS 差 °','late_arm_deg':'后期双臂 RMS 差 °','peak_deg':'倾角峰值 °','post_pose_deg':'后续腰臂目标误差 °','mean_forward_mps':'前进速度 m/s','advance_cm':'落脚前进量 cm','com_transfer_cm':'横向重心转移 cm','cadence':'步频 步/分','error_cm':'终点误差 cm'}
            add('连续量取各版共同存活且有读数的同组回合中位数。双肩外展和双臂 RMS 差都以各自的无推轨迹为基准，后续腰臂目标误差以示范轨迹为基准。\n')
            table(['连续量','N',*titles],[[label,a['paired'][k][0],*['%.3f'%x for x in a['paired'][k][1:]]] for k,label in terms.items() if k in a['paired']])
    add('## 传感与地面迁移\n')
    add('每项 12 个场景。触发列累计选动作的次数，同一次受推可以多次决策。每个基础动作分别用于多种条件。延迟补偿是单独实验，使用过期状态和上次控制做一步预测。\n')
    ls={'reference':'平地','noisy':'小幅状态噪声','delayed':'观测滞后 20 ms','push_clean':'受推','push_noise':'受推加噪声','push_delay':'受推加滞后','slope':'±3° 坡面','shards':'碎块地面'}
    table(['环境','版本','N','未跌倒','精停','完成','触发'],[[ls[g],{'p19':'P1.9','p111':'P1.11','predict':'P1.11 延迟补偿'}[k],*d[k]] for g in ls for d in [dd['stress'][g]] for k in ('p19','p111','predict') if k in d])
    add('## 连续三次受推与追加实验\n')
    add('每条路线只有一次初始化。三次受推都在前进或转向期间，第二与第三次之间要求停稳再走。提早跌倒的路线继续计入分母。累计受推列只计完整施加的脉冲。追加实验只使用了新种子，初始 24 例与后续 48 例的速度、转向、手势顺序和采样范围有区别。\n')
    old=load(R/'sequence/episodes.json')
    later=load(R/'adaptive/episodes.json')
    opts={'p19':'P1.9','p110':'P1.10','p111':'P1.11','no_arms':'关闭新增护臂','full':'P1.11','adaptive':'自适应候选'}
    records=[]
    for title,rows in [('初始三推',old)]+[(label,[r for r in later if r['suite']==t]) for label,t in [('新三推','triple'),('新单推','single'),('新无推','nominal')]]:
        for k in opts:
            a=[r for r in rows if r['family']==k]
            if a:records.append([title,opts[k],len(a),*[sum(r[i] for r in a) for i in ('alive','done','precise','exposures')]])
    table(['场景','版本','N','未跌倒','完成','精停','累计受推'],records)
    new=[]
    for g,l in [('triple','三推'),('single','单推')]:
        a=[r for r in later if r['family']=='full' and r['suite']==g]
        b=[r for r in later if r['family']=='adaptive' and r['suite']==g]
        assert [r['seed'] for r in a]==[r['seed'] for r in b]
        for key in ['alive','precise']:
            new.append([l+' / '+labels[key],*change(comparison([r[key] for r in a],[r[key] for r in b],np.random.default_rng(230104)))])
    add('下表为自适应候选减 P1.11。两者沿用相同的蒸馏网络。\n')
    table(['指标','N','新增成功','新增失败','差值','95% 区间','p'],new)
    add('## 单次受推中的失败分布\n')
    rows=load(DEST/'episodes.json')
    by={k:Counter(r['reason'] for r in rows if r['suite'] in ('push','brake') and r['family']==k) for k in NAMES}
    table(['判定','P1.9','P1.10','P1.11'],[[k,*[by[v][k] for v in NAMES]] for k in sorted(set().union(*[set(b) for b in by.values()]))])
    add('末段未稳、朝向和位置等各有独立判据。多项同时失败时按 [判定程序](../p17e/measures.py) 的顺序仅记录首个原因。双臂姿态、重心恢复和任务延续见 [配对指标](../p110/diagnostics/README.md)。\n')
    (P/'RESULTS.md').write_text('\n'.join(result),encoding='utf8')
if __name__=='__main__':build()
