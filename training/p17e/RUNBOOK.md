# P1.7E 本机操作说明

工作目录为 27_ODYSSEY\training。推荐用 D 盘工程入口。完整包已含原版 G1、P1.6 基础参数、P1.7 依赖和 P1.7E 的训练及评测文件。单独解压时保留 ASTERIA 与 training 的相对位置，按本机情况指定解释器。浏览回放无需运行训练。

## 调用与验证

~~~powershell
$sim = '..\..\26_ECHO\.sim\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $sim -B p17e/check17e.py
& $sim -B p17e/test17e.py audit --workers 9
& $sim -B p17e/report.py
~~~

在 Python 中把 training/p17e 加入搜索路径即可。调用示例运行一个新仿真，包含转弯和外力，默认不写盘。

~~~python
import sys
sys.path.insert(0, 'p17e')
from sim17e import motion, rollout
from measures import summarize
scene = motion(1811041, [(90, .18, 0.), (120, .23, .20)], [(126, 5., 63.)])
for name in ('old', 'trim_only', 'selected'):
    run = rollout(scene, 'policy17e', name)
    print(name, summarize(run))
~~~

主版本使用 policy17e.Controller()。每次环境重置创建新实例，50 Hz 调用 act(e, v, w)。v 为向前速度，单位 m/s，w 为偏航角速度，单位 rad/s。e 只含 dt 和只读的 data.qpos、data.qvel，输出是关节相对站姿的目标偏置。施加方式见 sim17e.py。模型需要理想基座速度与位姿估计，实验仅在仿真中验证。

| 参数入口 | 对应实验 |
|---|---|
| old | P1.7 mixed 完整基线 |
| trim_only | 旧版步态加新停车控制和微调 |
| raw | 自适应步态，关闭外加的停车控制和微调 |
| transient | 自适应步态和刹车过渡控制，关闭稳定后微调 |
| selected | 主版本。按开发集冻结的 guard 参数与停车控制 |
| no_observer | 关闭预测偏差对步态的触发，保留倾斜反馈 |

[主参数](run/policies/selected.npz) 需要上游参数，不能只复制单个 NPZ 使用。[冻结清单](run/policies/frozen.json) 记录主要依赖。轨迹中 model 是实验入口，policy 是生成时调用的记录器模块。telemetry 每行依次为速度预测偏差信号、快速调节权重和当前步时，对应执行一轮控制。NPZ 中第 0 个状态为复位，ctrl[i] 为到达第 i 个状态时使用的目标，cmd[i] 为从该状态出发的速度指令。接触数组用 contact_offsets 切片。完整参考路径保留至计划结束，跌倒后没有新增状态。

## 继续训练

在独立副本运行以下命令，避免改变冻结基准。--generations 在 --resume 时表示追加代数。训练会更新 run/guard，不会自动覆盖 run/policies 的评测选择。要测试新的优化结果，使用显式参数调用 rollout(scene, 'guard', np.load('p17e/run/guard/best.npy'))。正式评测请使用新的未见场景。

~~~powershell
& $sim -B -u p17e/tune.py --stage guard --resume --generations 1 --workers 8 --pop 12 --batch 4 --valid 15 --interval 5 --sigma .77 --seed 178461
~~~

## 从头复现训练

使用新建的独立副本，保留 G1、training/g1_env.py、p16、p17 和 p17e 顶层源码及模板。建立空的 p17e/run、p17e/work_rhythm 和 p17e/work_stop。将本包 work_stop/trim2/config.json 放到新副本 p17e/work_stop/trim_inputs/config.json。这是候选筛选所需的早期步态参数与训练起点快照，不含留出测试数据。命令假设当前目录为副本的 training。每个命令成功后再继续。分段训练 flow 便于保留第 10 代当时的最佳参数。该代恰在定期验证边界上。

~~~powershell
& $sim -B -u p17e/stop_fit.py stage1 --generations 30 --count 88 --dev 24 --batch 5 --pop 12
Copy-Item -LiteralPath p17e/work_stop/stage1/best.npy -Destination p17e/work_stop/best.npy
& $sim -B -u p17e/rhythm_fit.py --pilot --gens 21
& $sim -B -u p17e/rhythm_grid.py
& $sim -B -u p17e/rhythm_fit.py --id v2 --init trans --gens 23 --pop 10 --sigma .59
& $sim -B -u p17e/rhythm_pick.py --source v2 --count 12 --folder variants --freeze
& $sim -B -u p17e/tune.py --stage flow --workers 7 --generations 10
New-Item -ItemType Directory -Path p17e/run/dev/first
Copy-Item -LiteralPath p17e/run/flow/best.npy -Destination p17e/run/dev/first/flow.npy
& $sim -B -u p17e/tune.py --stage flow --workers 7 --resume --generations 24
& $sim -B -u p17e/stoptrim_probe.py trim2 --replay trim_inputs
Copy-Item -LiteralPath p17e/work_stop/trim2/best.npy -Destination p17e/work_stop/trim.npy
& $sim -B -u p17e/tune.py --stage combo --generations 32 --workers 9 --pop 12 --batch 4 --valid 13 --interval 5 --sigma .58 --seed 178409
& $sim -B -u p17e/choose.py panel --workers 9
& $sim -B -u p17e/observer.py
& $sim -B -u p17e/tune.py --stage guard --generations 32 --workers 10 --pop 12 --batch 4 --valid 15 --interval 5 --sigma .77 --seed 178461
& $sim -B -u p17e/qualify.py
& $sim -B -u p17e/test17e.py simulate --workers 10
& $sim -B -u p17e/test17e.py audit --workers 9
& $sim -B -u p17e/report.py
& $sim -B -u p17e/check17e.py
~~~

开发集按平地精停、站稳、基础通行、动作幅度与平顺度综合打分。候选先须在平稳和变速开发场景满足步频中位数 ≤185 步/分、支撑膝屈角中位数 ≤22°、全身关节加速度均方根中位数 ≤10.5 rad/s²。这些工程筛选阈值用于抑制碎步和深蹲，并非人体生理标准。具体见 [choose.py](choose.py) 和 [qualify.py](qualify.py)。优化器及接触仿真对数值细节敏感，跨版本、硬件或不同线性代数实现可能给出不同的候选和轨迹。

## 重建当前展示

以下命令对应随包的冻结结果。gallery17e.py 中的片段说明引用本次的实测数字，更换控制器或场景后须重新选择示例和核对说明。已有展示文件会被重建，建议在副本操作。

~~~powershell
& $sim -B p17e/gallery17e.py
& $sim -B p17e/interactive.py
& $sim -B p17e/cinema.py
& $sim -B p17e/bake17e.py
& 'D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe' -b --factory-startup -t 8 --python-exit-code 1 -q -P p17e/blender17e.py
~~~

本机验证使用 Windows 上的 Python 3.12.3、numpy 2.2.6、mujoco 3.3.7，视频另用 Pillow 11.3.0、imageio-ffmpeg 0.6.0 和微软雅黑、Consolas。Chrome 打开离线 HTML 需启用 WebGL。归档脚本 archive17e.py 在工程根目录创建 ASTERIA_G1_P17E.zip，逐文件核验 SHA-256 并拒绝覆盖同名压缩包。
