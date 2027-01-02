"""Paired outcomes, motion quality, ablations, conditional sample sizes and resampling intervals."""
from select112 import *
from summary111 import comparison
BINARY={'alive':'未跌倒','done':'任务完成','precise':'精停','recovered':'重心恢复','resumed':'任务延续','same_cue_resumed':'原手势与步行均延续','step_recovered':'调脚并恢复','step_resumed':'调脚后继续原任务'}
CONT={'h_rms':'角动量 RMS (kg·m²/s)','h_p95':'角动量 P95 (kg·m²/s)','residual':'偏离步态角动量参考 RMS','paired_h_rms':'相对无推轨迹的角动量差 RMS','blend_arm_jerk':'双臂 jerk (rad/s³)','blend_trunk_jerk':'腰部 jerk (rad/s³)','blend_wrist_cm':'双腕目标偏差 (cm)','blend_arm_rms_deg':'手势关节偏差 (°)','blend_span_deg':'双臂去均值 RMS (°)','blend_gain':'目标投影增益','peak_deg':'机体最大倾角 (°)','slip_mm':'足滑累计 (mm)','error_cm':'终点误差 (cm)','cadence':'步频 (步/分)','mean_forward_mps':'前进速度 (m/s)'}
TITLES={'push':'单次受推','triple':'连续受推三次','chain':'七段手势与中停重启','walk':'平地直行','slope':'修正后的坡面','clear':'其中无推坡面','shoved':'其中带推坡面','shards':'1.1 至 2.1 cm 碎块','riser':'3.2 cm 矮坎','ground':'坡面、碎块与矮坎合计','upper':'单推与三推的角动量对照','arms':'多次受推与 P1.11 取消新增护臂对照','intent':'手势过渡与指令预告的分项对照','causal':'无预告控制在受推任务的表现','sole':'关闭地形模块的对照'}
VERS={'p110':'P1.10','p111':'P1.11','p112':'P1.12','no_h':'关闭动量反馈','arms_off':'P1.11 关闭护臂','no_blend':'旧手势过渡','causal':'P1.12 无预告','no_ground':'关闭地形适应'}
def stats(pairs,names,rng):
    rows=[r for r in pairs if len(r)==len(names)]
    assert rows and all([x['family'] for x in row]==list(names) and len(set(x['seed'] for x in row))==1 for row in rows)
    out=dict(n=len(rows),names=names,counts={},medians={},binary={},changes={},plans=[sum(r[j]['plans'] for r in rows) for j in range(len(names))],
        reasons=[dict(Counter(r[j]['reason'] for r in rows)) for j in range(len(names))])
    for k in BINARY:
        v=np.array([[x[k] for x in r] for r in rows if all(x.get(k)!=None for x in r)],int)
        if not len(v):continue
        out['counts'][k]=[len(v)]+v.sum(0).tolist()
        out['binary'][k]={name:comparison(v[:,i],v[:,-1],rng) for i,name in enumerate(names[:-1])}
    for k in CONT:
        v=np.array([[x[k] for x in r] for r in rows if all(x['alive'] and x.get(k)!=None for x in r)],float)
        if not len(v):continue
        out['medians'][k]=[len(v)]+np.median(v,axis=0).tolist()
        d=v[:,-1]-v[:,-2]
        ci=np.percentile(np.median(rng.choice(d,(4000,len(d))),axis=1),[2.5,97.5])
        out['changes'][k]=dict(n=len(d),median_pair_delta=float(np.median(d)),ci95=ci.tolist(),lower=int((d<0).sum()),higher=int((d>0).sum()))
    return out
def table():
    seal()
    records=load(E12/'episodes.json');extra=load(E12/'variants.json')
    allrows={(x['seed'],x['family']):x for x in records+extra}
    plans=load(E12/'specs.json');groups={}
    rng=np.random.default_rng(591127)
    for name in TITLES:
        names={'upper':('no_h','p112'),'arms':('arms_off','p111','p112'),'intent':('no_blend','causal','p112'),'causal':('p111','causal','p112'),'sole':('no_ground','p112')}.get(name,FAMS)
        enabled={'clear':('slope',),'shoved':('slope',),'ground':('slope','shards','riser'),'upper':('push','triple'),'arms':('triple',),'intent':('chain',),'causal':('push','triple'),'sole':('slope','shards','riser')}.get(name,(name,))
        rows=[]
        for g,c,s in plans:
            if g not in enabled:continue
            if name=='clear' and c!='clear' or name=='shoved' and c!='push':continue
            row=[allrows[s['seed'],k] for k in names if (s['seed'],k) in allrows]
            if len(row)==len(names):rows.append(row)
        z=groups[name]=stats(rows,names,rng)
        print(name,z['counts']['alive'],z['counts']['precise'],z['plans'])
    save(E12/'summary.json',groups)
    strings=['# P1.12 分场景报告','',
        '每个场景以种子配对。计数列中 N 为可评价的总回合数，跌倒计入失败。连续量为同组各版本都未跌倒、有读数的轨迹中位数，统计时不补齐提前终止的动作。按种子重采样，二值差的 95% 区间使用 5,000 次，连续量的配对中位差使用 4,000 次。均属探索性分析，各组可能重叠。','']
    put=strings.append
    def block(headers,items):
        put('| '+' | '.join(headers)+' |')
        put('|:--|'+'--:|'*(len(headers)-1))
        for row in items:put('| '+' | '.join(map(str,row))+' |')
        put('')
    for k,z in groups.items():
        put('## '+TITLES[k]+'\n')
        names=z['names'];pretty=[VERS[v] for v in names]
        block(['指标','N']+pretty,[[BINARY[t],*u] for t,u in z['counts'].items()]+[['累计决策次数',z['n'],*z['plans']]])
        put('右列减去其左邻版本。差值及区间均为百分点，新增成功与新增失败为配对计数。\n')
        change=[]
        for t,v in z['binary'].items():
            c=v[names[-2]]
            change.append([BINARY[t],c['gains'],c['losses'],'%+.1f'%(c['diff']*100),'%+.1f 至 %+.1f'%tuple(a*100 for a in c['ci95'])])
        block(['结局','新增成功','新增失败','差值','95% 区间'],change)
        items=[]
        for t,d in z['medians'].items():
            ch=z['changes'][t]
            items.append([CONT[t],d[0],*['%.3f'%a for a in d[1:]],'%+.3f'%ch['median_pair_delta'],'%+.3f 至 %+.3f'%tuple(ch['ci95'])])
        block(['连续量','N']+pretty+['配对中位差','95% 区间'],items)
    put('受推时角动量取每次受推后 0.02 至 1.12 s 的所有可用帧，无推时取整段。角动量参考由无推步态拟合。相对无推差只在本版本使用相同种子和指令去除外力后计算。切换指标覆盖动作切换前 0.24 至后 0.70 s，腕部误差和投影针对窗口内非零手势。\n')
    (HERE12/'RESULTS.md').write_text('\n'.join(strings),encoding='utf8')
if __name__=='__main__':table()
