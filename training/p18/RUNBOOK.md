# P1.8 本机复现与检查

下列命令以 Windows PowerShell 为例，在工程的 training 目录运行。已实测 Python 3.12.3、NumPy 2.2.6、MuJoCo 3.3.7、Pillow 11.3.0、imageio-ffmpeg 0.6.0、Blender 4.5.18 LTS。训练为 CPU 多进程仿真和 NumPy 参数优化，仅渲染需要图形环境。无需连接机器人。归档已包含数据、控制器、检查点、所需旧版依赖和离线成片。

## 查看与核验

双击 [主片](run/eval/G1_P18.mp4) 或用支持 WebGL 的浏览器打开 [交互页](run/eval/replay.html)。两份文件均可离线使用。也可在 Blender 打开 [工程文件](run/eval/G1_P18.blend)，按空格播放。时间轴 50 fps，共 3,562 帧，含半速和定格。正常速度显示全部 50 Hz 采样，半速重复每帧。MP4 为 25 fps，正常速度每两个控制步取一帧。跌倒后只保持最后观测姿势。

~~~powershell
$sim = '..\..\26_ECHO\.sim\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $sim -B -u p18/check18.py
~~~

上面的解释器位于本机相邻的 26_ECHO 工程。换目录解压后，把 $sim 指向可用的同版本 Python。检查程序比较输入散列、策略、仿真状态和轨迹，加载两份全身检查点并以零新增代数检查恢复，验证改变未来指令不会改变已经发生的控制。原工程中还会逐回合核对 P1.7E 保存的 152 条旧记录。独立压缩包仅保留本次复测表和旧版运行依赖。

## 训练

下面是本次调用。首次重跑请在一份单独的工程副本中保留原始输入和旧版本，将新实验与原 run、work_bridge 输出分开存放。优化程序拒绝覆盖非空训练目录。仅训练第一轮新候选可以把 --id 换成其他名字。第二轮默认读取 run/mimic1/best.npy。用于选型的两个目录名由 freeze18.py 指定。

~~~powershell
& $sim -B -u p18/bridge_fit.py soft1 --generations 20 --pop 10 --batch 3 --interval 4
& $sim -B -u p18/bridge_panel.py panel --origin soft1 --count 40 --seed 2152020
Copy-Item -LiteralPath 'p18\work_bridge\panel\best.npy' -Destination 'p18\work_bridge\best.npy'
& $sim -B -u p18/learn18.py
& $sim -B -u p18/train18.py --id mimic1 --workers 10 --generations 28 --sigma .64 --valid 12 --interval 4
& $sim -B -u p18/screen18.py mimic1
& $sim -B -u p18/train_more.py --id mimic2 --workers 10 --generations 20 --sigma .53 --valid 14 --interval 4 --pop 12 --batch 4
& $sim -B -u p18/freeze18.py
~~~

[过渡模块的训练记录](work_bridge/README.md) 另含筛选方法。正式使用的 work_bridge/best.npy 与 work_bridge/panel/best.npy 相同。全身训练按每代共享随机样本进行镜像 CMA-ES 搜索，同时保留分布均值、协方差、路径、步长、随机数状态、开发集最优参数和日志。参数在运行时还要经过 actor18.py 的上下界裁剪。运行复现程序前请确认文件散列对应同一次训练。

**继续训练已有检查点**时，--generations 是增加的代数。以下示例会在实验副本上增加 4 代。请使用与首次一致的参数、种子和代码。--workers 可按机器负载调整。

~~~powershell
& $sim -B -u p18/train_more.py --id mimic2 --workers 8 --generations 4 --sigma .53 --valid 14 --interval 4 --pop 12 --batch 4 --resume
~~~

## 测试与生成影片

以下命令会重新生成当前实验目录中的评测和回放。重新选择参数后使用新的测试种子，保留现有 72 个场景作为回归对照。仅播放已交付影片无需运行命令。

~~~powershell
& $sim -B -u p18/evaluate18.py --workers 10
& $sim -B -u p18/reel18.py
& $sim -B -u p18/interactive.py
& $sim -B -u p18/compare_human.py
& $sim -B -u p18/cinema.py
& $sim -B -u p18/bake18.py
& 'D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe' -b --factory-startup -t 6 --python-exit-code 1 -q -P p18\blender18.py
& $sim -B -u p18/check18.py --record
~~~

- 策略入口为 actor18.Controller()，每次重置新建对象，act(view,v,w,cue) 每 20 ms 返回相对于站姿的 29 个关节目标偏置。view 包含只读 qpos、qvel 和 dt。动作编号 0 至 7 依次表示自然步态、右臂示意、左臂示意、右手前探、左手前探、双臂展开、倾身查看、双手收拢。
- [控制循环](sim18.py) 记录时间、基座、关节、目标、执行器力、脚底接触、位置及终止原因。片中 19 条轨迹可逐帧读取。其余回合保存参数、初态种子、指令、逐场分数及状态散列，可用 evaluate18.perform 重算。
- [第一轮](run/mimic1/state.npz) 和 [第二轮](run/mimic2/state.npz) 检查点对应程序中固定的 22 个全身参数。单独的 [步态过渡检查点](work_bridge/soft1/state.npz) 管理 20 个参数。实际部署到该仿真工程需保留步态过渡权重、run/fit/human.npz、run/chosen.npy 和既有运动控制依赖。
- [原始骨架处理](rawhuman/README.md) 可以独立重跑。所选 G1 Moves 记录已附散列，learn18.py 默认验证后离线拟合。使用 archive18.py 创建新归档时要求目标文件不存在，以防覆盖旧版本。smoke18.py --archive 在独立临时目录核验并加载归档。
