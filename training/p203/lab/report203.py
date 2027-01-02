"""Publish paired comparisons and timing traces. All 16 seeds, including unsuccessful attempts."""
from run203 import *
from whole import reference

NAMES=dict(P201='P2.0.1',P202='P2.0.2',P203='P2.0.3')
KEYS=[
('success','完成任务并撤手稳站','sum'),
('fall','跌倒','sum'),
('arrival','到位通过','sum'),
('cruise_cm','巡航触地前后脚距，cm','median'),
('steady_cm','稳态触地前后脚距，cm','median'),
('steady_mps','稳态前速，m/s','median'),
('fixed_step_cm','同路段触地脚距，cm','median'),
('cruise_speed','巡航前速，m/s','median'),
('fixed_mps','同路段平均前速，m/s','median'),
('cadence_spm','巡航步频，步/分','median'),
('clearance_mm','巡航摆脚离地峰值，mm','median'),
('clean_end','末段无短调整','sum'),
('readjust','末次有效前进后再次卸载，总次数','sum'),
('balance_lag_s','停车指令至双足稳定，s','median'),
('sway_cm','停车指令前 1 秒至后 1.2 秒质心横摆，cm','median'),
('resway_cm','末次有效落地后 1 秒质心横摆，cm','median'),
('backtrack_cm','末次有效落地后 1 秒质心回撤，cm','median'),
('max_recoil_cm','同窗任意时刻最大回撤，cm','median'),
('residual_py_rms','同窗横向动量 RMS，kg·m/s','median'),
('residual_both','同窗双足各承担超过 15% 机重的比例','pct'),
('residual_drift_mm','同窗连续承重球心水平位移，mm','median'),
('slip_mm','全回合足滑代理，mm','median'),
('position_cm','操作门限判定时水平误差，cm','median'),
('entry_gap_cm','门限判定时前后错步间距，cm','median'),
('door_gap_cm','首次触门错步间距，cm','median'),
('lever_gap_cm','首次触杆错步间距，cm','median'),
('final_gap_cm','末态错步间距，cm','median'),
('work_gap_min_cm','操作期间最小错步间距，cm','median'),
('stagger5','全操作期间错步至少 5 cm 的回合','sum'),
('work_dual','触门至复电两脚各承担超过 15% 机重的比例','pct'),
('wrist_lead_s','抬腕领先停稳时间，s','median'),
('wrist_overlap_s','移动与抬腕并行时间，s','median'),
('quiet_trunk_deg','起步前静立躯干角，°','median'),
('entry_trunk_deg','操作门限判定时躯干角，°','median'),
('door_trunk_deg','首次触门躯干角，°','median'),
('lever_trunk_deg','首次触杆躯干角，°','median'),
('door_push_trunk_deg','推门冲量加权躯干角，°','median'),
('lever_push_trunk_deg','拨杆冲量加权躯干角，°','median'),
('push_trunk_deg','全部接触冲量加权躯干角，°','median'),
('lean_trunk_deg','接触相对静立的前倾，°','median'),
('push_waist_deg','接触时腰关节俯仰，°','median'),
('push_pelvis_deg','接触时骨盆俯仰，°','median'),
('final_trunk_deg','末态躯干角，°','median'),
('work_peak_trunk_deg','操作阶段最大躯干角，°','median'),
('lever_shift_shoulder_cm','门限判定至拨杆右肩前送，cm','median'),
('lever_shift_reach_cm','同期右掌相对右肩前伸，cm','median'),
('lever_shift_palm_cm','同期右掌相对双脚前伸，cm','median'),
('lever_shift_com_cm','同期质心相对双脚前送，cm','median'),
('push_com_cm','接触质心相对双足中点位置，cm','median'),
('final_com_cm','末态质心相对双足中点位置，cm','median'),
('recovery_com_cm','接触至末态质心回收，cm','median'),
('recovery_trunk_deg','接触至末态躯干回正，°','median'),
('door_peak_N','推门峰值合计法向力，N','median'),
('lever_peak_N','拨杆峰值合计法向力，N','median'),
('door_impulse_Ns','推门法向冲量，N·s','median'),
('lever_impulse_Ns','拨杆法向冲量，N·s','median'),
('power_on','复电时刻，s','median'),
('duration','实际记录时长，s','median')]
PAIR_KEYS='cruise_cm steady_cm steady_mps fixed_step_cm cruise_speed cadence_spm readjust balance_lag_s sway_cm resway_cm backtrack_cm max_recoil_cm residual_py_rms slip_mm door_gap_cm lever_gap_cm lean_trunk_deg lever_shift_shoulder_cm lever_shift_com_cm recovery_com_cm door_peak_N lever_peak_N'.split()

def verify(source):
    files=read(source/'manifest.json')
    for p,k in {**files['raw'],**files['scripts']}.items():assert digest(T/p)==k,p
    for key in ('forces','kinematics'):
        for p,k in files[key].items():assert digest(source/key/p)==k,p
    return read(source/'trials.json')

def vector(rows,tag,k):
    return np.asarray([x.get(k) for x in rows[tag]],float)
def compute(folder,data,tags):
    rows={n:sorted([r for r in data if r['tag']==n],key=lambda x:x['seed']) for n in tags}
    assert all([x['seed'] for x in v]==list(SEEDS) for v in rows.values())
    keys=sorted({k for r in data for k,v in r.items() if isinstance(v,(float,bool,int)) and k!='seed'})
    summary={};paired={}
    for n in tags:
        summary[n]={}
        for k in keys:
            a=vector(rows,n,k);a=a[np.isfinite(a)]
            if len(a):
                summary[n][k]=dict(n=len(a),mean=a.mean(),median=np.median(a),sum=a.sum(),min=a.min(),max=a.max())
    for baseline in tags[:-1]:
        pk=tags[-1]+'-'+baseline;paired[pk]={}
        for k in keys:
            x=vector(rows,baseline,k);y=vector(rows,tags[-1],k)
            d=y-x;valid=np.isfinite(d);d=d[valid]
            if len(d)==0:continue
            b=np.random.default_rng(2031207).integers(0,len(d),(10000,len(d)))
            low,high=np.percentile(d[b].mean(1),[2.5,97.5])
            paired[pk][k]=dict(n=len(d),mean=d.mean(),lo=low,hi=high,old=np.median(x[valid]),new=np.median(y[valid]),
                               lower=int((d<0).sum()),higher=int((d>0).sum()))
    write(folder/'summary.json',summary);write(folder/'paired.json',paired)
    table(folder/'paired.csv',[dict(comparison=tag,metric=k,**v) for tag,b in paired.items() for k,v in b.items()])
    return rows,summary,paired
def fmt(q,how,precision=2):
    if not q:return '—'
    val=q['median']
    s=str(int(q['sum'])) if how=='sum' else f'{100*val:.1f}%' if how=='pct' else f'{val:.{precision}f}'
    return s+('' if q['n']==16 else f"（n={q['n']}）")

def publish(preview=False):
    dest=O/'holdout'
    if preview:dest=dest/'partial'
    tags=TAGS[:-1] if preview else TAGS
    if not preview:
        data=verify(dest);challenge=verify(O/'challenge');movie=verify(O/'film')
        assert len(data)==48 and len(movie)==3 and len(challenge)==10
    else:data=read(dest/'trials.json');challenge=movie=[]
    names=[NAMES[k] for k in tags]
    rows,s,pairs=compute(dest,data,tags)
    lines=['# G1 全身接触协调实测','',
      f"常规场景 2108300–2108315，逐种子核对工况及起始状态相同。每版 16 例，共 {sum(x['verified_substeps'] for x in data):,} 个 2 ms 物理步。影片种子与附加工况单列。",'',
      '连续量报告各版中位数，标注总次数或回合的行按计数。未发生的接触不计为零角度，缺测项在表中标出有效 n。峰值力与冲量按完整记录统计，未触碰为零。失败回合保留。','',
      '[指标与复算](../README.md)　·　[逐回合](trials.csv)　·　[着地事件](landings.csv)　·　[各相位姿态](phases.csv)　·　[配对区间](paired.csv)','',
      '## 常规组','', '|指标|'+'|'.join(names)+'|','|---|'+'---:|'*len(tags)]
    for k,label,how in KEYS:
        lines.append('|'+label+'|'+'|'.join(fmt(s[tag].get(k),how,3 if k in ('cruise_speed','steady_mps','fixed_mps') else 2) for tag in tags)+'|')
    lines+=['','## 逐回合配对','',
      f'{names[-1]} 减去各基线，逐种子作差后取均值，并给出 95% 自助区间。仅对两版均有实测值的同一回合求差。每次按配对种子有放回重采样 10,000 次，随机种子 2031207。区间未校正多重比较。','',
      '|指标|'+'|'.join(names[:-1])+'|','|---|'+'---:|'*(len(tags)-1)]
    for k,label,mode in KEYS:
        if k not in PAIR_KEYS:continue
        def describe(p):
            if k not in p:return '—'
            v=p[k]
            return f"{v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]"+('' if v['n']==16 else f"（n={v['n']}）")
        lines.append('|'+label.replace('总次数','次/回合')+'|'+'|'.join(describe(p) for p in pairs.values())+'|')
    src=T/'p18/rawhuman/08_04.npz';human=reference(src)
    write(dest/'cmu.json',dict(path=src.relative_to(T).as_posix(),sha256=digest(src),**human))
    lines+=['','## 与 CMU 08_04 的纯运动学参照','',
      '统一以两踝沿直行方向的间距峰值作参照，脚距峰值并非足底重新承重时刻。真人与机器人速度、体型不同，不能视为同速试验。未为真人推算地面力、接触力或全身质心。','',
      '|对象|前速 m/s|峰值异侧踝距 cm|髋膝踝折线长 m|踝距 / 折线长|步频 步/分|','|---|---:|---:|---:|---:|---:|']
    for tag in tags:
        lines.append('|'+NAMES[tag]+'|'+'|'.join(fmt(s[tag].get(k),'median',n) for k,n in zip(('cruise_speed','ankle_peak_cm','leg_m','ankle_ratio','ankle_spm'),(3,2,3,3,1)))+'|')
    lines.append(f"|CMU 08_04|{human['mps']:.3f}|{human['ankle_peak_cm']:.2f}|{human['leg_m']:.3f}|{human['ankle_ratio']:.3f}|{human['ankle_spm']:.1f}|")
    lines+=['','## 停车分割敏感性','',
      '按三组卸载阈值重算末段无短调整的回合数。有效前进要求该脚净前移至少 6 cm。','',
      '|体重比例及持续时间|'+'|'.join(names)+'|','|---|'+'---:|'*len(tags)]
    for k,label in [('clean_end_1','1% · 60 ms'),('clean_end','2% · 80 ms'),('clean_end_5','5% · 100 ms')]:
        lines.append('|'+label+'|'+'|'.join(fmt(s[tag].get(k),'sum') for tag in tags)+'|')
    lines+=['','## 未完成回合','']
    failed=[r for r in data if not r['success']]
    if not failed:lines.append('常规组全部完成。')
    for r in failed:
        reasons=[]
        if not r['arrival']:
            reasons.append('未通过到位门限')
            for k,label,cap in [('entry_yaw_rad','偏航 rad',.18),('position_cm','水平误差 cm',6.),('entry_tilt_rad','倾角 rad',.15),('entry_speed_mps','速度 m/s',.10)]:
                if r.get(k) is not None and abs(r[k])>=cap:reasons.append(f"{label} {r[k]:.4f}，绝对值上限 {cap}")
        if r['fall']:reasons.append('跌倒')
        if not r['power']:reasons.append('未复电')
        if not r['stable']:reasons.append('终态不稳')
        if not r['cleared']:reasons.append('未离开接触区')
        lines.append(f"- [{NAMES[r['tag']]} · {r['seed']}](../../../{r['path']})　"+'，'.join(reasons)+'。')
    lines+=['','## 逐步重放核对','',
        f"常规组末秒平均双足竖直合力为机重的 {min(r['stat_bw'] for r in data):.5f}–{max(r['stat_bw'] for r in data):.5f} 倍。非足接地 {sum(r['nonfoot_contacts'] for r in data)} 条，额外设备接触 {sum(r['extra_contacts'] for r in data)} 条。动量变化与重力、地面及设备冲量平衡残差最大 {max(r['momentum_err_Ns'] for r in data):.5f} N·s 每 20 ms，含积分离散误差。"]
    if not preview:
        surprises=[]; model=None
        for r in data:
            if not r['extra_contacts']:continue
            if model is None:
                src=T/r['path']
                with np.load(src) as raw:model=force.origin(json.loads(str(raw['scenario'])))[0]
            with np.load(dest/'forces'/r['cache']) as a:
                for i,fixture,robot,v in json.loads(str(a['other'])):
                    surprises.append(dict(tag=r['tag'],seed=r['seed'],time_s=i*.002,cabinet=fixture,robot=model.geom(robot).name,normal_N=v))
        records=dest/'unexpected.csv'
        if surprises:
            table(records,surprises)
            lines+=['','### 操作目标外的接触','',
                '以下采样单独统计。触门与拨杆力仅覆盖任务接触面，因此不包含撞到其他部件的力。完成并稳站是原任务判据，无法排除先前意外碰撞。详见[逐点记录](unexpected.csv)。','']
            for n,seed,item,link in sorted({(v['tag'],v['seed'],v['cabinet'],v['robot']) for v in surprises}):
                v=[x for x in surprises if (x['tag'],x['seed'],x['cabinet'],x['robot'])==(n,seed,item,link)]
                lines.append(f"- {NAMES[n]} · {seed} 的 {link} 在 {v[0]['time_s']:.3f}–{v[-1]['time_s']:.3f} 秒期间接触 {item}，共 {len(v)} 个采样点，单点峰值 {max(x['normal_N'] for x in v):.2f} N。采样点数不等于独立碰撞次数。")
        land=list(csv.DictReader((dest/'landings.csv').open(encoding='utf-8-sig')))
        late=[]
        for r in rows['P203']:
            if not r.get('readjust'):continue
            for v in land:
                if v['tag']=='P203' and int(v['seed'])==r['seed'] and float(v['off_s'])>=r['anchor_s'] and float(v['on_s'])<=(r['door_contact'] or r['duration']):
                    late.append(f"- [{r['seed']}](../../../{r['path']})　{'左脚' if v['side']=='L' else '右脚'}于 {float(v['off_s']):.3f}–{float(v['on_s']):.3f} 秒卸载 {v['unloaded_ms']} ms，前向位移 {float(v['dx_cm']):+.2f} cm，侧移 {float(v['dy_cm']):+.2f} cm，最低足底球离地峰值 {float(v['clearance_mm']):.2f} mm。")
        if late:lines+=['','### P2.0.3 末次有效迈步后的再次卸载','',*late]
    if challenge:
        lines+=['','## 附加工况','',
         '困难组和负对照仅运行 P2.0.3，负对照期望设备保持断电。','',
         '|种子|分组|模式|成功|复电|误复电|跌倒|推门峰值 N|拨杆峰值 N|','|---|---|---|---|---|---|---|---:|---:|']
        for r in challenge:
            lines.append(f"|{r['seed']}|{r['group']}|{r['mode']}|"+'|'.join('是' if r[k] else '否' for k in ('success','power','false_on','fall'))+f"|{r['door_peak_N']:.2f}|{r['lever_peak_N']:.2f}|")
    if movie:
        lines+=['','## 影片样例 2016010','',
        '同一初态拍摄回合，与统计样本分开。详见[各相位](../film/phases.csv)和[每次落地](../film/landings.csv)。','',
        '|版本|巡航触地脚距 cm|末次落地横摆 cm|回撤 cm|首次触门错步 cm|接触时前倾 °|末态前倾 °|质心回收 cm|复电 s|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in movie:
            lines.append('|'+NAMES[r['tag']]+'|'+'|'.join(f"{r[k]:.2f}" if r.get(k) is not None else '—' for k in ('cruise_cm','resway_cm','backtrack_cm','door_gap_cm','push_trunk_deg','final_trunk_deg','recovery_com_cm','power_on'))+'|')
    (dest/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    for tag in tags:print(tag,[(k,fmt(s[tag].get(k),m)) for k,z,m in KEYS if k in ('success','cruise_cm','cadence_spm','resway_cm','backtrack_cm','readjust','door_gap_cm','push_trunk_deg','recovery_com_cm','slip_mm')])
if __name__=='__main__':publish('--preview' in sys.argv)
