"""Generate public paired summary tables directly from validated trajectory results."""
from space19 import *
NAMES={'level':'四档直行','walk':'上一版平地任务','action':'上一版复合动作','chain':'长序列切换',
       'newlevel':'新增直行','newchain':'新增长序列','challenge':'新增外力干扰'}
LABELS={'walk_push':'行进受推','brake_push':'刹车受推','move_and_reach':'抬手受推','sequence':'长序列','straight':'直行','curve':'弯道','tempo':'变速','restart':'中停再启动','brake':'刹车受推','push':'行进受推','reach':'伸手','open':'展开双臂','corner':'转弯换手','pause':'中停并重新起步','rapid':'快速切换','force':'手势中受推','multi':'变速、手势与中停'}
KEYS={'mean_forward_mps':'实测前向速度 m/s','cadence':'步频 步/分','advance_cm':'实测步长 cm','width_cm':'落脚宽度 cm','short_fraction':'短于 7.5 cm 的落脚比例','com_transfer_cm':'质心向支撑侧偏移 cm','hip_amplitude_cm':'骨盆横移半幅 cm','correct_side':'质心位于支撑侧的时间比例','heel_first':'落地时脚跟更低的比例','toe_last':'离地前脚尖更低的比例','double_support':'双脚同时接地比例','pelvis_pp_L':'对齐踝部周期的骨盆横移峰峰值 / 腿长','lateral_corr':'与真人骨盆横移波形的相关系数','lateral_rms':'与真人骨盆横移波形的归一化误差','rotation_corr':'肩髋相对旋转相关系数','knee_corr':'膝屈伸相关系数','foot_corr':'足部俯仰相关系数','swing_corr':'摆臂相关系数','support_knee_deg':'支撑期屈膝角 °','cmd_jerk':'速度切换全身角加加速度 rad/s³','switch_jerk':'手势切换全身角加加速度 rad/s³','arm_jerk':'手势切换双臂角加加速度 rad/s³','release_jerk':'收手双臂角加加速度 rad/s³','pose_deg':'腰臂动作 RMSE °','lag_ms':'双臂相对参考的时差 ms','wrist_cm':'双腕距离误差 cm','slip_mm':'累计足滑 mm','path_mean_cm':'沿途偏差 cm','peak_deg':'骨盆峰值倾角 °','settle_s':'末段停稳时间 s','error_cm':'终点误差 cm'}
def table():
    d=load(EVAL/'scores.json');old=load(RUN/'versionA/scores.json');safe=load(EVAL/'protection.json')
    out=['# P1.9 配对评测表','',
         '每个计数都包括跌倒样本。下方连续量只取双方都没有跌倒、且该指标可以计算的配对回合。表中分别给出每版中位数、逐回合差值的中位数，以及对差值进行 3,000 次自助抽样的 95% 区间。两个中位数的差通常不等于配对差值的中位数。','',
         '## 总览','','| 场景 | 回合 | P1.8 未跌倒 | P1.9 未跌倒 | P1.8 精停 | P1.9 精停 | 新增通过 | 丢失通过 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
    def count(label,r):
        a,b=r['old'],r['new']
        return f"| {label} | {r['n']} | {a['alive']} | {b['alive']} | {a['precise']} | {b['precise']} | {r['gained']} | {r['lost']} |"
    for k in NAMES:out.append(count(NAMES[k],d[k]))
    out+=['','前四组用于检查原有功能。开发期间已查看过第一版在这些场景的结果。最后三组共 88 个新场景，在追加恢复训练和选型后用于独立复核。','',
          '## 在相同外力下比较缩步保护','','在新增的 48 次受扰测试中，P1.9 加入保护前走完 %d 次、精停 %d 次，加入保护后走完 %d 次、精停 %d 次。这里两侧均用 P1.9 的步态。'%(safe['old']['alive'],safe['old']['precise'],safe['new']['alive'],safe['new']['precise']),'',
          '| 回归场景 | 总数 | 保护前未跌倒 | 保护后未跌倒 | 保护前精停 | 保护后精停 |','|---|---:|---:|---:|---:|---:|']
    for k in ['level','walk','action','chain']:
        a,b=old[k]['new'],d[k]['new']
        out.append(f"| {NAMES[k]} | {old[k]['n']} | {a['alive']} | {b['alive']} | {a['precise']} | {b['precise']} |")
    for key,title in NAMES.items():
        r=d[key]
        out+=['',f'## {title}','','| 类别 | 回合 | P1.8 未跌倒 | P1.9 未跌倒 | P1.8 精停 | P1.9 精停 | 新增通过 | 丢失通过 |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for k,v in r['groups'].items():
            label=f'{int(k[5:])/1000:.3f} m/s' if k.startswith('speed') else LABELS.get(k,k)
            out.append(count(label,v))
        out+=['','| 指标 | 配对数 | P1.8 | P1.9 | 配对差 | 95% 区间 |','|---|---:|---:|---:|---:|---:|']
        for k,name in KEYS.items():
            if k in r['paired']:
                v=r['paired'][k];lo,hi=v['ci95']
                out.append(f"| {name} | {v['n']} | {v['old']:.3f} | {v['new']:.3f} | {v['median_delta']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    out+=['','[完整回合表](run/eval/episodes.csv) · [各档速度与分组原始统计](run/eval/scores.json) · [无保护与有保护的独立对比](run/eval/protection.json)']
    (HERE/'RESULTS.md').write_text('\n'.join(out)+'\n',encoding='utf8')
if __name__=='__main__':table()
