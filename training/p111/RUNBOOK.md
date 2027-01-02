# P1.11 本机操作与复现

## 直接使用

双击 [PLAY_G1.cmd](PLAY_G1.cmd) 进入本机 MuJoCo 键盘模式。窗口获得焦点后短按按键即可，速度和手势会保持到下一条指令。建议依次按 W、3、D、J、1、A、4、W、0、S，每条相隔约一秒。随时转向和受推仍有跌倒可能。按 Esc 退出，跌倒后本次仿真自动结束。

| 按键 | 动作 |
|---|---|
| W / A / D | 前进 / 向左转弯前进 / 向右转弯前进 |
| S 或空格 | 停步。手势单独控制 |
| 0 / 1 / 2 | 自然步态 / 右臂示意 / 左臂示意 |
| 3 / 4 | 右手前探 / 左手前探 |
| 5 / 6 / 7 | 双臂展开 / 倾身查看 / 双手收拢 |
| I / K / J / L | 沿世界坐标 +X / −X / +Y / −Y 推躯干。默认 4.5 N·s，持续 100 ms |

窗口显示当前控制指令、恢复动作、控制调用耗时和累计超时。脚本只操作软件模型。带窗口的实时渲染速度与电脑当前负载有关。在 [交互回放](film/replay.html) 中可转动三台 G1 的视角、跳到受推/落脚帧、俯看脚印、叠加动捕目标。网页是离线记录，直接浏览器打开。新动作由 MuJoCo 窗口实时生成。

## 启动和复测

在 27_ODYSSEY 的 training 目录运行以下 PowerShell 命令。Windows 11，Python 3.12.3、NumPy 2.2.6、MuJoCo 3.3.7、Pillow 11.3.0、imageio-ffmpeg 0.6.0。当前机器已配置相邻的 26_ECHO 虚拟环境。转移电脑时自行指定具有这些依赖的 Python。训练用 CPU 多进程，Blender 仅用于回放。

~~~powershell
$sim = '..\..\26_ECHO\.sim\Scripts\python.exe'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'

# 任选一条。关闭当前窗口后才会执行下一条。
.\p111\PLAY_G1.cmd
.\p111\PLAY_G1.cmd --adaptive
.\p111\PLAY_G1.cmd --off
.\p111\PLAY_G1.cmd --preset
.\p111\PLAY_G1.cmd --triple
~~~

默认 full 保留护臂。adaptive 随实时状态缩减新增的手臂响应。off 只关掉新增护臂，保留动捕手势、腰部响应与原平衡器。preset 为单推回放 6812253，triple 为三推回放 6968105。按键模式的控制指令独立于场景预设。程序以种子确定初态和摩擦系数。

~~~powershell
# 无窗口的快速检查
.\p111\PLAY_G1.cmd --check
& $sim -B p111/check111.py
& $sim -B p111/smoke111.py --archive
& $sim -B p111/film/cinema111.py --check
& $sim -B p111/film/cinema111.py --sequence --check
node p111/film/verify_web.cjs

# 预设的三次受推，可添加 --viewer。无窗口时自动核对动力学轨迹。
& $sim -B p111/live111.py --seed 6968105
& $sim -B p111/live111.py --seed 6968112
& $sim -B p111/live111.py --seed 7271000 --arms adaptive
& $sim -B p111/live111.py --seed 7271000 --arms off

# 复现按键操作。第一条在窗口内按原时钟运行，第二条会跌倒。
& $sim -B p111/live111.py --seed 6812253 --viewer --rehearse
& $sim -B p111/live111.py --seed 6812253 --rehearse --impulse 6

# 读取优化器、随机数状态和依赖指纹，零代恢复测试，不更新参数
& $sim -B p111/tune111.py --id coord --workers 1 --generations 0 --pop 10 --batch 4 --sigma .57 --valid 16 --interval 4 --resume
~~~

检查脚本验证这个归档的具体训练步数、冻结输入、未来手势和扰动的因果测试、数字有效性、配对、视频、Blender 与轨迹散列。跨版本或不同数值环境不保证逐位一致。解压复测需要把 ASTERIA_G1_P111.zip 放在 training 的上一级。仅使用解压结果时可以运行不带 --archive 的 smoke111.py。

## 从头复现实验

发布目录为已冻结记录。需要重新训练时，在新的工作副本中保留所有旧版依赖、p111 脚本与 film 代码和模板，使用空白的 p111/run 目录。保留原工程以便比较。单次受推的最终策略选择阶段会拒绝覆盖 final.npz。原版没有在线候选试算，训练时需要先采集 P1.10 的动作代价，耗时主要在采集。

~~~powershell
& $sim -B -u p111/gather111.py 1320 8
& $sim -B -u p111/distill111.py
& $sim -B -u p111/tune111.py --workers 8 --id coord --generations 20 --pop 10 --batch 4 --sigma .57 --valid 16 --interval 4
& $sim -B -u p111/choose111.py 8
& $sim -B -u p111/eval111.py 8
& $sim -B -u p111/checkspeed111.py
& $sim -B -u p111/eval111.py 8 --ablate
& $sim -B -u p111/stress111.py 6
& $sim -B -u p111/summary111.py
& $sim -B -u p111/keyboard111.py
& $sim -B -u p111/sequence111.py 7
& $sim -B -u p111/adaptive111.py 8
& $sim -B -u p111/livebench111.py
& $sim -B -u p111/report111.py
~~~

采集按种子追加。最初用 480 条路线检查流程，再追加至 1,320 条，pilot 中保留了最初的拟合。蒸馏脚本以固定种子从样本重新训练，保存每网选定权重、归一化和逐轮指标，未保存 Adam 中途状态。可从中断处续跑的是 CMA-ES 搜索。加 --resume 后 generations 表示新增代数，参数、随机种子和源文件需要与 config.json 一致。已完成冻结后若要试新代数，应另用工作副本并重新选择和评测。磁盘中如有中断的 eval 日志，评测程序将按既有场景顺序继续。计时应在无其他重负载的情况下单独执行。

## 生成视频及工程

~~~powershell
& $sim -B -u p111/film111.py
& $sim -B -u p111/film/cinema111.py
& $sim -B -u p111/film/web111.py
node p111/film/verify_web.cjs
& $sim -B -u p111/sequencefilm111.py
& $sim -B -u p111/film/cinema111.py --sequence
& $sim -B -u p111/bake111.py
$blender = 'D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe'
& $blender -b --factory-startup -t 4 --python-exit-code 1 -q -P p111\blender111.py
~~~

本机使用 Blender 4.5.18 LTS 和微软雅黑字体。动作、网格与标签保存在 blend 内。重新烘焙前由 bake111.py 生成 poses.npz，归档省略了该中间文件。视频制作依赖本机可用的 MuJoCo 离屏渲染和 FFmpeg，计时与图形渲染分开。archive111.py 采用独占创建并核对每个文件的 SHA-256，不覆盖既有压缩包。
