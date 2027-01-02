"""Deterministic paired reporting, one independent unit per route."""
from core113 import *
def paired(data,seed=1138080):
    rng=np.random.default_rng(seed)
    m={(r['seed'],r['family']):r for r in data}
    def compare(group,a,b,k,metric):
        indexes=[i for i,key in m if key==a and m[i,a]['suite']==group and (i,b) in m]
        p=[(m[i,a],m[i,b]) for i in indexes]
        valid=[(r[k],s[k]) for r,s in p if r.get(k)!=None and s.get(k)!=None and (metric=='rate' or (r['alive'] and s['alive']))]
        if not valid:return
        x,y=np.asarray(valid,dtype=float).T
        v=y-x;fn=np.mean if metric=='rate' else np.median
        l,u=np.quantile(fn(rng.choice(v,(5000,len(v))),axis=1),[.025,.975])
        return dict(suite=group,before=a,after=b,metric=k,type=metric,valid=len(v),total=len(indexes),
                    a=fn(x),b=fn(y),delta=fn(v),lower=l,upper=u,more=int(sum(v>0)),less=int(sum(v<0)))
    stats=[]
    for g in dict.fromkeys(r['suite'] for r in data):
        for a,b in [('p111','p113'),('p112','p113'),('p113','height'),('range112','height'),('no_mpc','p113'),('no_wbc','p113'),('old_flow','p113'),('causal','p113')]:
            for k in ('alive','stopped','precise','done','fine','unsafe','recovered','resumed','step_adjusted','step_resumed','error_cm','peak_deg','slip_mm','h_rms','recovery_s','step_world_cm','com_lat_jerk','com_lat_accel','com_lateral_cm','dual_support','com_vel_z','contact_sd_ms','step_cm','cadence','leg_accel_rms','blend_arm_jerk','blend_trunk_jerk','blend_wrist_cm','blend_span_deg','release_jerk'):
                row=compare(g,a,b,k,'rate' if k in ('alive','stopped','precise','done','fine','unsafe','recovered','resumed','step_adjusted','step_resumed') else 'continuous')
                if row:stats.append(row)
    return stats
def summarize_all():
    data=load(E13/'episodes.json')+load(E13/'variants.json')
    stats=paired(data)
    save(E13/'paired.json',stats)
    def f(x):return '—' if x==None else ('%.4f'%x).rstrip('0').rstrip('.')
    lines=['# P1.13 三代同场评估','',
        '每个种子均使用同一张场景表、引力、初态、摩擦、命令、外力。单推按无推对照评分，继续原任务只在仍有行走命令时判定。所有跌倒均计入比例。各指标的中位数只取三版都存活且有数值的样本。','',
        '|场景|版本|总数|未跌倒|完成|精停|非足底等异常|恢复|继续原任务|调脚并继续|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def ratio(rows,key):
        x=[r[key] for r in rows if r.get(key)!=None]
        return str(sum(x))+'/'+str(len(x)) if x else '—'
    names={'push':'单推','triple':'三推','chain':'七段动作','walk':'直行','slope':'坡道','shards':'碎块','riser':'台阶','burst':'密集三推'}
    for g,title in names.items():
        for k in (*VERSIONS,'range112','height','no_mpc','no_wbc','old_flow','causal'):
            rr=[r for r in data if r['suite']==g and r['family']==k]
            if not rr:continue
            fields=['alive','done','precise','unsafe','recovered','resumed','step_resumed']
            lines.append('|'+title+'|'+k+'|'+str(len(rr))+'|'+'|'.join(ratio(rr,t) for t in fields)+'|')
    print('\n'.join(lines[:29]))
    lines+=['','## 三版共同样本','','|场景|指标|共同存活数|P1.11|P1.12|P1.13|','|---|---|---:|---:|---:|---:|']
    by={(r['seed'],r['family']):r for r in data}
    joint={}
    for g,title in names.items():
        rows=[[by[i,k] for k in VERSIONS] for i,k in by if k=='p111' and by[i,k]['suite']==g]
        joint[g]={}
        for name in ('com_lat_accel','com_lat_jerk','com_lateral_cm','dual_support','contact_sd_ms','com_vel_z','slip_mm','step_cm','cadence','leg_accel_rms','h_rms','peak_deg','blend_arm_jerk','blend_trunk_jerk','blend_span_deg','blend_wrist_cm','release_jerk','error_cm','recovery_s'):
            chosen=[[r[name] for r in trio] for trio in rows if all(r['alive'] and r.get(name)!=None for r in trio)]
            if not chosen:continue
            med=np.median(chosen,axis=0)
            joint[g][name]=dict(n=len(chosen),values=med)
            lines.append('|'+title+'|'+name+'|'+str(len(chosen))+'|'+'|'.join(map(f,med))+'|')
    save(E13/'joint.json',joint)
    lines+=['','## 配对统计','','两两比较只纳入有定义的配对，连续指标还要求两版共同存活。各回合取后者减前者，二元指标报告比例差，连续指标报告差值中位数。区间用相同种子的配对样本重采样 5,000 次，取 2.5% 至 97.5% 分位数。未作多重比较校正。全成功等退化样本的自举区间可能为零宽，不能当作零风险证明。','','|场景|基准|比较版|指标|配对数|基准值|比较值|配对差|95% 区间|','|---|---|---|---|---:|---:|---:|---:|---:|']
    for r in stats:
        if r['metric'] not in ('alive','precise','resumed','step_resumed','com_lat_jerk','blend_arm_jerk','blend_wrist_cm','slip_mm','unsafe','error_cm'):continue
        lines.append('|'+names[r['suite']]+'|'+r['before']+'|'+r['after']+'|'+r['metric']+'|'+str(r['valid'])+'|'+'|'.join(f(r[k]) for k in ('a','b','delta'))+'|['+f(r['lower'])+', '+f(r['upper'])+']|')
    (H13/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':summarize_all()
