"""Build the report from the retained source measurements, never a selected successful subset."""
from physics import O,STATS,json,Path,np,digest
from statistics import median
import csv
def data(p):return json.loads(p.read_text(encoding='utf8'))
def row(s,keys):
    return '| '+' | '.join([s,*keys])+' |'
def result():
    p=data(O/'paired.json')
    cards=data(O/'manifest/Main.json')
    rows=list(csv.DictReader((O/'paired.csv').open(encoding='utf-8-sig')))
    md=['# 原速步态对照与独立动力学复核','',
        '[四版原速与真人动捕](Main.mp4)　·　[逐回合实测](paired.csv)　·　[配对区间与分层统计](paired.json)','',
        '四列依次是 P2.0.6、P2.0.7 冻结版、P2.0.7 温和节奏调整版 match0 和 P2.0.8。首例 2188000 跌倒，单独收入 Limits。为完整展示到站过程，主片另选取 4 m 组四版巡航速度极差最小的一例 '+str(cards['inputs'][0]['metrics']['seed'])+'，极差约 0.0054 m/s。这个样本只说明一次完整表现，成败比例仍按全部留出回合统计。录像保留原始时间轴，较早结束的一侧会显示终帧判定。蓝线表示左脚，橙线表示右脚，薄荷绿圆点表示整机质心。俯视图的脚线是足底四个碰撞球构成的前后中线，承重超过 20 N 时加粗，长短与方位不作动画补偿。每格为 10 cm，横纵等比例。','']
    if (O/'balance.json').is_file():
        md.extend(['[Balance.mp4](Balance.mp4)　沿用主片同一初态和镜头，右列换为稳态候选。试过风格候选后追加的比较，所用起点已经见过。动作表现应结合速度、步幅、停车误差和完整样本判断。','',
           '[Rescue.mp4](Rescue.mp4)　2188000 从静止单独重跑两次。左列风格候选在 6.22 秒跌倒，右列稳态候选独立走到终点。两列均从第一步开始使用各自权重，全程没有策略切换或接管。[五版逐例记录](balance.csv)　·　[配对差与区间](balance.json)',''])
    if (O/'manifest/Long.json').is_file():
        md.extend(['[Long.mp4](Long.mp4)　20 m 组取编号最小的两个起点 2189000 和 2189001。左侧跌倒，右侧到位并稳站。两例都是 P2.0.8，同一指令，起步侧、摩擦、侧向误差与姿态初值不同。[全部 100 条](long.csv)　·　[统计](long.json)',''])
    for file,notes in [('Matched','八米走停。按四个版本巡航实速极差最小选取，要求每条轨迹至少有三次有效巡航触地，不筛选成败。左右分别是 P2.0.7 节奏调整版和 P2.0.8。'),('Limits','边界回合。两侧均为 P2.0.8，工况及起点可能不同。影片以实测触发的终止时刻为准。')]:
        book=O/'manifest'/(file+'.json')
        if book.is_file():
            v=data(book)
            seq='、'.join(str(k['metrics']['seed']) for k in v['inputs'])
            md.extend([f'[{file}.mp4]({file}.mp4)　{notes}编号为 {seq}。',''])
    md.extend(['## 主片时间轴',''])
    frames=0
    for q in cards['shots']:
        view=dict(front='正面',side='侧面',full='先侧面，3.80–7.40 秒切正面，然后回侧面',feet='足部特写与受力图')[q['view']]
        md.append(f'- {frames/25:.2f} 秒　{q["title"]}。{view}。机器人从原回合第 {q["start_tick"]*.02:.2f} 秒起播放。')
        frames+=q['frames']
    md.extend(['',
        '真人部分使用独立留出的 CMU 08_04 原始骨架。一次固定旋转校正地面，未使用变速。人体与 G1 分别按身高取景。人体绿色点是骨盆，未测真人质心或地面反力。人体参考全段实速约 %.3f m/s，与低速机器人无同速关系。人体以 120 Hz 最近时间采样，最大时差 1/240 秒。机器人用 50 Hz 控制记录每隔一帧取样。仅取景中心的跟随平移采用平滑。均输出为 1920×1080、25 fps 的 H.264。'%(cards['inputs'][-1]['speed']),
        '',
        'Carnegie Mellon University Graphics Lab Motion Capture Database, NSF EIA-0196217. BVH conversion by Bruce Hahne, cgspeed. [本机动捕来源](../../p18/rawhuman/README.md)',
        '',
        '## 相同初态的四版对照','',
        '20 个独立初态，前 10 个 4 m，后 10 个 8 m，均为 0.405 m/s 指令的平地仿真。四版共 80 条实录，按初态、速度、指令、侧偏及地面摩擦逐组核验。下表对所有有效回合取中位数，二元结果按全部工况计数。四版本实速极差不超过 0.020 m/s 的工况有 %d 组，另见 paired.json 的 matched 项。未做主观评分。'%len(p['matched_seeds']),''])
    versions=['P206','P207','Mild','New']; labels=['P2.0.6','P2.0.7 冻结','P2.0.7 节奏','P2.0.8']
    values=[p['summary'][k] for k in versions]
    if (O/'balance.json').exists():
        labels.append('P2.0.8 稳态')
        values.append(data(O/'balance.json')['summary']['Balance'])
    if (O/'long.json').exists():
        lg=data(O/'long.json')
        labels.append('P2.0.8 长道')
        values.append(lg['summary']['New'])
    md.append(row('指标',labels))
    md.append(row('---',['---:']*len(values)))
    for key,name in [('cross','跨越目标前 5 cm'),('goal_once_and_stable','到位且末秒稳站'),('goal_at_end_and_stable','终帧仍在位且稳站'),('fall_any','跌倒'),('any_unload','停车后再卸载')]:
        md.append(row(name,[f"{z[key].get('count',0)}/{z[key]['n']}" for z in values]))
    fields=[('cruise_mps','巡航实速 m/s',3),('step_cm','触地脚距 cm',2),('mean_step_cm','速度与步时推算步长 cm',2),('cadence_spm','步 / 分',1),
        ('interval_cv_pct','步时变异系数 %',2),('transfer_ms','换重延迟 ms',0),('support_com_cm','单支撑期质心向承重侧偏移 cm',2),
        ('single_fraction','单支撑时间占比',3),('single_asym_pct','左右单支撑时长不对称 %',2),('contra_r','对侧腕踝相关',3),
        ('clearance_p95_cm','足底离地 P95 cm',2),('style','训练风格模型评分',3),
        ('slip_mm_m','承重点滑移 mm/m',2),('peak_bw','足底峰值合力 / 体重',2),('abs_work_J_m','机械功代理 J/m',1),
        ('speed_at_60cm','剩余 60 cm 时前速 m/s',3),('speed_at_20cm','剩余 20 cm 时前速 m/s',3),
        ('stop_sway_cm','停车横摆 cm',2),('last20cm_sway_cm','最后 20 cm 起横摆 cm',2),('stop_back_mm','停车回撤 mm',2),('final_error_cm','终帧平面误差 cm',2)]
    for key,name,nd in fields:md.append(row(name,[f"{z[key]['median']:.{nd}f}" if key in z else '—' for z in values]))
    md.extend(['','[审计源码](physics.py)　·　[旧版统一判据](../../p207/audit/README.md)　·　[片源与逐帧解码记录](manifest/)','',
       '同一初态做配对差，二元项看比例差，其余取逐对差值的中位数，对初态有放回抽样 5,000 次给出描述性 95% 区间。训练风格模型评分用于检验目标函数响应，未独立验证人类偏好。到位采用全程未跌倒、曾到位和最后一秒稳站的组合，严格列还要求终帧仍在位。末秒稳站要求至少 96% 双支撑、倾角小于 0.15 rad、平面速度小于 0.085 m/s。到位同时要求平面误差小于 6 cm、偏航绝对值小于 0.18 rad、倾角小于 0.15 rad、平面速度小于 0.10 m/s。停靠未完成时没有定义的指标留空。','',
       '- 巡航截取 1 秒后至停车命令前 0.75 秒。落脚须足底至少连续四帧悬空后接地。脚距用此时脚底中心相对另一脚的前后有符号间隔。推算步长取巡航速度乘平均步时。步频采用 60 除以中位步时。窗口与开发筛选不同。',
       '- 每帧负载取此前 10 个 2 ms 物理步的平均值。单支撑要求仅一足负载达到 7% 体重。左右不对称为左右时长差绝对值除以总单支撑时长。换重延迟从接地至该脚连续两帧至少承受双脚负载的一半且达到四分之一体重，取首达的时间差，400 ms 内未达的次数另记。单支撑偏移是质心相对双脚中点沿承重方向的横向距离。只描述幅度，不能单独解释为自然度。',
       '- 前速用首次跨越指定剩余距离之前 0.20 秒的骨盆净前移除以时间。停车横摆用停车命令前 0.10 秒至后 1.05 秒的质心横向极差，同时报告首次进入最后 20 cm 至结束的整段极差，减少切换时刻差异导致的偏差。',
       '- 再卸载统计停车命令起 1.05 秒内，单脚负载从至少 7% 体重降到其下且持续至少 80 ms 的新事件。必要的恢复步也可能计入。若无停车指令，分母不含该例。',
       '- 重积分仅读取场景和 29 路控制，从原始站姿及有种子的初始扰动开始。各控制点核查位置、速度、接触、足位、质心和执行器力。500 Hz 全量测量足底滑移与峰值。旧版 P2.0.7 冻结策略及节奏调整版另行按权重重算指令，P2.0.8 策略输出由主线另查。','',
       '录影片源、审计脚本与轨迹 SHA-256 保存在 records 与 manifest。终帧判据使用最后一条仿真状态，25 fps 画面可能比最后一条 50 Hz 记录早 20 ms。'])
    md+=['','## 本机复现','',
        '先运行主线的 New 短道和长道测试，以及 Balance 在同一批短道的测试。下列命令从 training 目录执行。旧版仿真脚本创建新文件，遇到已有轨迹时会核对工况并复用。重积分脚本仅在源码和输入及复核文件哈希均一致时复用对应记录。','',
        '~~~powershell',
        "$py='..\\..\\26_ECHO\\.sim\\Scripts\\python.exe'",
        '& $py -B p208/screen/baselines.py',
        '& $py -B p208/screen/physics.py P206 P207 Mild New',
        '& $py -B p208/screen/physics.py New --start 2189000 --count 100',
        '& $py -B p208/screen/physics.py Balance',
        '& $py -B p208/screen/rescue.py --stats',
        '& $py -B p208/screen/stats.py',
        '& $py -B p208/screen/stats.py --long',
        '& $py -B p208/screen/reels.py --seed 2188005 --title Main',
        '& $py -B p208/screen/details.py --limits 2188000 2188015',
        '& $py -B p208/screen/details.py --matched',
        '& $py -B p208/screen/longfilm.py',
        '& $py -B p208/screen/rescue.py',
        '& $py -B p208/screen/balancefilm.py',
        '& $py -B p208/screen/report.py',
        '~~~','',
        '只检查已有影片可运行以下命令。','',
        '~~~powershell',
        '& $py -B p208/screen/reels.py --title Main --check',
        '& $py -B p208/screen/reels.py --title Balance --check',
        '& $py -B p208/screen/details.py --check Matched Limits Long Rescue',
        '~~~']
    (O/'README.md').write_text('\n'.join(md)+'\n',encoding='utf8')
if __name__=='__main__':result()
