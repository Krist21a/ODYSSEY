# 本机复现和检查

工程入口为 27_ODYSSEY 下的 training 目录。归档内包含离线运行所需的旧版代码、模型与动作数据。测试环境是 Windows、Python 3.12.3、MuJoCo 3.3.7、NumPy 2.2.6、Pillow 11.3.0、imageio-ffmpeg 0.6.0 和 Blender 4.5.18。训练使用多进程 CPU。离线回放不要求重新训练，无硬件调用。

## 查看与核验

可以直接双击 [影片](run/eval/G1_P19.mp4) 或用支持 WebGL 的浏览器打开 [交互页](run/eval/replay.html)。点击动作段跳转，可在足部、上身、正面等视角下逐帧查看。首帧还没有解算脚底力，显示为横线。Blender 工程只有两台 G1，50 fps，时间轴含 10 个章节、半速和定格。中文标签已转换成几何，保存时仍可能出现 Windows 字体无法使用相对路径的提示。

在 training 目录打开 PowerShell，设置本机解释器路径。解包到其他目录时可替换 $sim。

~~~powershell
$sim = '..\..\26_ECHO\.sim\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $sim -B -u p19/check19.py
~~~

检查包括 3 个主要训练分支的源码与依赖散列、恢复优化状态、750 余条主评测记录、旧版的 224 条完全一致性核对、30 条成片轨迹、未来指令不影响前缀、MP4 帧数和 Blender 时间轴。零新增代数的恢复测试不会做新优化。独立上身分支的检验在 [work_coord](work_coord/README.md) 内。

## 读取控制器

~~~python
from pathlib import Path
import sys
sys.path.insert(0, str(Path('p19').resolve()))
from evaluate19 import perform
from space19 import motion
from motion19 import support
s = motion(5012093, [(100,.20,0.), (94,.22,.18), (84,0.,0.), (122,.20,-.18)], stop=108)
s['cues'] = [[40,123,1], [123,216,4], [216,293,7], [293,380,5]]
for name in ['p18','p19']:
    roll = perform(name,s)
    print(name,roll.fall,support(roll))
~~~

使用 release19.Controller() 在每次 reset 后新建对象，调用 act(view,v,w,cue) 得到相对站姿的 29 维目标偏置。可用的 cue 依次是 0 自然运动、1 右臂示意、2 左臂示意、3 右手前探、4 左手前探、5 双臂展开、6 倾身查看、7 双手收拢。传感状态是只读 qpos、qvel，接口还包含 dt。与旧版一致，基座位置和速度来自模拟器，尚未验证实机估计噪声。

最终加载 [run/final.npz](run/final.npz) 的恢复参数和 [run/strideA/best.npy](run/strideA/best.npy) 的步态参数，还依赖 [run/target.npy](run/target.npy)、P1.8 的拟合结果、步态过渡、全身动作参数以及先前各版运动控制权重。主版本仍保留 P1.8 的手势控制，独立上身和联合优化的候选都没有被选入主版本。[run/policy.npz](run/policy.npz) 是首次步态选型记录，最终版另有恢复层。

## 训练记录

| 分支 | 代数 | 训练控制步 | 开发验证步 | 参数选择 |
|---|---:|---:|---:|---|
| 步态 A | 32 | 315,506 | 87,614 | 第 16 代开发最优 |
| 上身衔接 | 17 | 144,747 | 44,618 | 独立试验保留柔和变体 |
| 联合训练 B | 24 | 368,946 | 78,896 | 第 20 代开发最优，未入主版本 |
| 缩步恢复 | 18 | 178,565 | 67,230 | 42 组筛选后选末代分布中心 |
| 总计 | 91 | 1,007,764 | 278,358 | 另有先导、筛选和评测 |

下列命令记录原流程。训练目录非空时会拒绝无意覆盖。完整重训可在新的实验副本中保留所有源码、human 数据和旧版依赖，使用空的 p19/run 目录与新的 work_coord 输出。只试跑第一轮时，可把 --id 改为新的名字。恢复旧实验前请保留交付副本。

~~~powershell
& $sim -B p19/human/gait_reference.py
& $sim -B p19/human/maneuvers.py
& $sim -B p19/human/audit.py
& $sim -B p19/target19.py
& $sim -B -u p19/train19.py --id strideA --workers 9 --generations 32 --sigma .58 --valid 14 --interval 4 --pop 12 --batch 3
& $sim -B -u p19/work_coord/train.py fit --generations 17 --pop 10 --batch 3 --interval 4
& $sim -B -u p19/work_coord/panel.py screen --count 24 --seed 3108010
Copy-Item -LiteralPath 'p19/work_coord/screen/best.npy' -Destination 'p19/work_coord/best.npy'
Copy-Item -LiteralPath 'p19/run/strideA/best.npy' -Destination 'p19/run/chosen.npy'
& $sim -B -u p19/adapt19.py --id strideB --generations 24 --sigma .53 --workers 10 --pop 12 --batch 4 --valid 14 --interval 4
& $sim -B -u p19/freeze19.py 10
& $sim -B -u p19/evaluate19.py 10
Copy-Item -LiteralPath 'p19/run/eval' -Destination 'p19/run/versionA' -Recurse
& $sim -B -u p19/recover19.py --generations 18 --id reflex --pop 10 --batch 4 --valid 14 --interval 3 --sigma .66 --workers 10
& $sim -B -u p19/guard_select.py 10
~~~

先导试验用来选择训练起点，scout.py 会按当前 stride19.INIT 重新扫参。原记录 pilot.npz 基于早期初值，正式参数以日志与 state.npz 为准。正式训练的开发种子、采样分布、参数尺度及优化状态保存在各训练分支的 config.json、progress.jsonl 和 state.npz。续训时 --generations 表示新增代数。以下示例在实验副本中多训练 3 代。

~~~powershell
& $sim -B -u p19/recover19.py --generations 3 --id reflex --pop 10 --batch 4 --valid 14 --interval 3 --sigma .66 --workers 10 --resume
~~~

## 最终评测及回放

已有归档包含 versionA 的记录和最终策略，可以从这里独立重跑。以下步骤会写入当前实验的评测和媒体文件。首次评测保留了旧基线状态散列，最终比较在 288 个场景上沿用同一路径和 P1.8 记录，另起 88 个新场景，48 个受推场景还有未启用保护的步态 A 对照。confirm19.py 中的保护层对照在落盘时单独标为 strideA。

~~~powershell
& $sim -B -u p19/confirm19.py 10
& $sim -B -u p19/tables19.py
& $sim -B -u p19/reel19.py
& $sim -B -u p19/cinema19.py
& $sim -B -u p19/interactive.py
& $sim -B -u p19/bake19.py
& 'D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe' -b --factory-startup -t 6 --python-exit-code 1 -q -P p19\blender19.py
& $sim -B -u p19/check19.py --save
~~~

## 指标与局限

- 步长按交替的异侧有效落脚中心位置差投影到局部前进方向，取中位数。只统计连续运动段内相隔 0.12–1.10 秒的相邻异侧事件。短步阈值为 7.5 cm，属于工程指标。步频沿用 P1.8 的落脚时差统计，剔除跨越静止段的间隔。
- 骨盆横移在机器人局部水平坐标系中相对两踝中点测量。全身质心来自 MuJoCo 的 subtree_com，在单脚支撑时相对两脚接触球中心中点测量，朝支撑脚为正。只统计连续行走 0.44 秒以后的样本。双脚受力为每个 20 ms 控制周期最后一次求解的接触力投影到世界竖直轴，接触状态和几何间隙则由周期末姿态重新计算。数值不是周期平均力。
- 步态对照采用原始人体 08_04 的两个完整周期，去除航向和骨盆平移后按踝分离峰对齐。原片显示的真人估计值由可见时段计算，和完整周期的诊断值有少量差异。人体没有直接测力记录。膝、踝和肩髋均为骨架几何估计。
- 角加加速度是对 50 Hz 仿真关节角速度二阶差分所得。手势切换、速度切换和收手均使用 0.70 秒窗口，取并集避免重复计帧。腰臂误差在手势指令期间对 17 维目标角计算。连续量按双方存活的场景配对，精停和跌倒率按全部场景计数。双侧都踏过、总计至少四次有效落脚，长中停及终点双脚站稳，终点位置误差不超过 5 cm、航向误差不超过 0.15 rad，才记为精停。沿用 [P1.7E 判定](../p17e/measures.py)。
- 影片以真实姿态和控制状态复算。正常速度每两个控制步输出一帧，半速每步一帧。Blender 以 50 fps 保存两台 G1 的连杆位姿，正常速度保留每个控制步，半速重复样本。状态散列与第一遍评测对照，不通过时拒绝出片。
