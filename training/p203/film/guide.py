"""Create the version-specific viewing guide from the two encoded timelines."""
from pathlib import Path
import json,hashlib
O=Path(__file__).resolve().parent
def load(name):return json.loads((O/name).read_text('utf8'))
def digest(name):return hashlib.sha256((O/name).read_bytes()).hexdigest()
info=load('sources.json');more=load('close_sources.json')
for movie,meta in (('BodyAndReach.mp4','qc.json'),('ReachAndReturn.mp4','close_qc.json')):
    assert digest(movie)==load(meta)['sha256']
sim=info['simulation'];fixtures=more['movie_inputs']
assert [z['sha256'] for z in sim]==[z['sha256'] for z in fixtures]
rows=[]
def append(label,v):
    rows.append('|'+label+'|'+ '|'.join(v)+'|')
for label,key,precision in [('巡航落脚间距 cm','cruise_gap_cm',1),('末次有效迈步后 1 秒内质心回撤 cm','recoil_cm',1),('停稳时刻 s','rest',2),('首次触门 s','door_contact',3),('触门时两脚前后差 cm','contact_stagger_cm',1),('触门时躯干前倾 °','pitch_door',2),('首次触杆 s','lever_contact',3),('触杆时躯干前倾 °','pitch_lever',2),('复电 s','power_on',3),('末帧躯干前倾 °','pitch_end',2)]:
    append(label,[f"{v['results'][key]:.{precision}f}" for v in sim])
for label,key in [('触杆时相对起点的质心前移 cm','lever_contact'),('结束操作时相对起点的质心前移 cm','end_sec')]:
    append(label,[f"{v['events'][key]['com_cm']:.2f}" for v in fixtures])
table='\n'.join(rows)
t=fixtures[-1]['events']
text=f"""# ASTERIA · P2.0.3　从走近到撤手

[四方原速对比](BodyAndReach.mp4)　·　[前倾与重心回收慢放](ReachAndReturn.mp4)　·　[主片帧号](sources.json)　·　[慢放帧号](close_sources.json)

## 原速片　29.96 秒

| 片中时间 | 观看重点 |
|---|---|
| 0–4.00 秒 | 三版 G1 和 CMU 08_04 自然行走。上排正面看重心，右侧机位看步幅 |
| 4.00–6.32 秒 | 三台 G1 按各自停稳时刻对齐。真人为 CMU 16_33 减速停步 |
| 6.32–8.80 秒 | 看手臂摆动如何转为前伸。真人 CMU 18_02 是走近握手，手腕时序仅供参考 |
| 8.80–11.80 秒 | 放大最后三次落脚。前视图的橙色代表机器人右脚，蓝色代表左脚。下排看前后脚位置 |
| 11.80–29.96 秒 | 从相同初态连续播放三个完整仿真回合。机位沿前进方向独立跟拍，18.28 秒开始转向公共机位，19.16 秒起共用同一摄影机。P2.0.3 在影片 {11.8+t['door_contact']['record_s']:.2f} 秒附近首次触门，{11.8+t['power_on']['record_s']:.2f} 秒附近复电 |

三台 G1 的绿色点为整机质心与地面投影。真人动捕绿点为骨盆关节。真人与 G1 的目标、速度和比例不同。为避免遮挡，正面和足部特写隐藏机柜，工作镜头用原始机柜状态。灯光只读取复电事件。完整段显示 [0, 18.16) 秒，每 40 ms 取第一个 50 Hz 控制样本。片中事件在时间达到后点亮，标注的接触时刻采用物理日志。

## 慢放片　20 秒

以各机首次触门的最近一个 20 ms 采样点对齐。画面第 5.00 秒为触门附近，第 {t['lever_contact']['frame']/25:.2f} 秒为 P2.0.3 首次触杆附近，第 {t['power_on']['frame']/25:.2f} 秒为复电附近。每个控制点显示一帧，速度为原速一半，未插入姿势。三列为同一绝对机位，画面左上数字为各自真实仿真时间。

- 绿色方向线平行于躯干局部竖轴，平移到身后留白处。浅色虚线表示世界竖直方向。图中角度由 torso_link 的 +Z 轴在世界 XZ 平面的投影算出，前倾为正。透视投影会影响线段在屏幕上的夹角。
- 黄色曲线表示整机质心前向坐标与双足八个接触球平均前向坐标之差，以开始操作时的数值为零点。曲线从各自开始操作至最后显示帧，灰色部分为尚未播到的实测数据。纵轴范围三列统一，刻度线依次标记触门、触杆和复电。
- 右上角的力为此前 20 ms 内门或杆的掌面法向接触峰值。零读数可以出现在先前已经发生接触的工作阶段。

## 同一示例的实测数据

种子 2016010。仅给出影片所用的单回合读数，独立留出场景统计另见研究报告。

| 指标 | P2.0.1 | P2.0.2 | P2.0.3 |
|---|---:|---:|---:|
{table}

“巡航落脚间距”以竖直载荷从低于机重 2% 持续至少 80 ms 后恢复承重的时刻识别落地，取 1 秒至停车指令前 0.75 秒区间的异侧脚前后间距中位数。末次有效迈步要求摆脚净前进至少 6 cm，质心回撤取落地后一秒内最前位置减窗口末位置。原速片第四段的三次落脚沿用 50 Hz 几何触地日志，数值表示两脚当时的前后间距，包含并脚时的收步。具体时刻可能与力阈值法不同。承重横条取左右足 10 个相邻物理步的竖直力均值，再计算左、右占比。

## 轨迹、动捕与核验

- [P2.0.1](../../p201/run/release/movie.npz)、[P2.0.2 定版](../../p202/stance/movie.npz)、[P2.0.3](../run/movie.npz)。从相同种子和初始状态重放 29 路执行器命令，逐 2 ms 恢复足底力和物理接触。逐采样核对姿态、速度、质心、接触与复电记录，视频只从重放通过的原始姿态渲染。
- Carnegie Mellon University Graphics Lab Motion Capture Database，NSF EIA-0196217。BVH conversion by Bruce Hahne，cgspeed 2010。[动捕资料](../../p18/rawhuman/README.md) · [18_02](../../p201/human/18_02.json)。每帧选取最接近的 120 Hz 采样。每段统一旋转和平移，08_04 按整段低踝点拟合校平约 {info['human']['08_04']['floor_pitch_degrees']:.2f}°。未逐帧锁脚，未提供真人同机柜操作或真人测力台数据。
- 两部影片均为静音 H.264，1920 × 1080，25 fps。[主片质检](qc.json)和[慢放质检](close_qc.json)逐帧解码，对照未压缩原画缩略图并核对帧号、输入记录与脚本摘要。

在 training 目录使用本项目 Python 环境复查影片。去掉 --check 会重新渲染对应影片。

```powershell
& ..\\..\\26_ECHO\\.sim\\Scripts\\python.exe -B p203/film/make.py --check
& ..\\..\\26_ECHO\\.sim\\Scripts\\python.exe -B p203/film/close.py --check
```
"""
(O/'README.md').write_text(text,encoding='utf8')
print(table)
