# P1.12 本机操作及复现实验

## 直接看与操作

打开 [章节导航](film/index.html) 或 [自由视角](film/replay.html)。导航页与 MP4 保持原有相对位置。自由视角把九条路线的数据嵌入网页，可以断网使用。若浏览器不能播放，可分别打开 [主片](film/G1_P112.mp4)、[测距短片](film/range/G1_Range.mp4) 或 [Blender 多场景工程](run/eval/G1_P112.blend)。Blender 只用于回放。

双击 [PLAY_G1.cmd](PLAY_G1.cmd) 开始本机 MuJoCo 键盘控制。W 前走，A、D 左右转，S 停车。0 回到自然摆臂，1、2 右左示意，3、4 右左前探，5 展臂，6 前倾，7 收拢。I、K、J、L 沿世界坐标 +X、−X、+Y、−Y 各施加 45 N、100 ms 的外力。按 Esc 退出。手动输入未知下一条命令。此项目不连接实体机器人。

以下 PowerShell 命令从 27_ODYSSEY 的 training 文件夹运行。预设演示每次选一条即可。

~~~powershell
.\p112\PLAY_G1.cmd --check
.\p112\PLAY_G1.cmd --preset
.\p112\PLAY_G1.cmd --hands
.\p112\PLAY_G1.cmd --triple
.\p112\PLAY_G1.cmd --slope
.\p112\PLAY_G1.cmd --range
.\p112\PLAY_G1.cmd --ankle
~~~

第一条无窗口快速演练按键。其余依次为换手受推 8212025、七段手势 8232000、三次受推 8222009、下坡 8252011、附加仿真测距 8263001 和支撑踝实验 8714000。最后两个是单独的研究条件。

## 核验与复测

本机使用 Python 3.12.3、NumPy 2.2.6、MuJoCo 3.3.7、Pillow 11.3.0、imageio-ffmpeg 0.6.0。另用 Node.js 检查网页控制逻辑，Blender 4.5.18 生成三维工程。归档含 G1 资产及各代运行依赖文件，未复制 Python 虚拟环境、Node 或 Blender。移机后请将 $sim 指向相同环境的 python.exe。启动器先查相邻工程 26_ECHO，再查 PATH。请保持代码和资产的相对路径及文件字节不变。

~~~powershell
$sim = '..\..\26_ECHO\.sim\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $sim -B p112/check112.py
& $sim -B p112/motion/check_transition.py
& $sim -B p112/terrain/test_ground.py 3 -3 --push
& $sim -B p112/film/cinema112.py --check
& $sim -B p112/film/cinema112.py --range --check
node p112/film/verify_web.cjs
& $sim -B p112/smoke112.py --archive
~~~

最后一条从 training 上一级的 ASTERIA_G1_P112.zip 读出所有文件，核对 SHA-256 清单，在临时目录复跑受推和同版无推对照，检查冻结权重和两段视频。无 ZIP 时去掉 --archive 可验证工作文件。Node 测试覆盖交互脚本，未对浏览器显卡渲染作保证。

~~~powershell
& $sim -B p112/live112.py --seed 8222009 --policy p112
& $sim -B p112/live112.py --seed 8252011 --policy p111 --unpaced
& $sim -B p112/live112.py --seed 8212025 --policy p112 --viewer
& $sim -B p112/train112.py --workers 1 --generations 0 --pop 8 --batch 4 --valid 14 --sigma .52 --interval 4 --resume
~~~

无窗口预设按 20 ms 调度，加 --unpaced 则尽快运行。--viewer 显示窗口。主面板可用 p110、p111、p112，关闭已知手势预告、动量反馈、坡度补偿或新过渡的实验分别用 causal、no_h、no_ground、no_blend。最后一条只加载 [优化器状态](run/balance/state.npz) 和配置，用于验证可续训。需要继续更新时，在工作副本内将 0 改为新增代数。续训后应按新实验重新选模和评估，原 [冻结清单](run/freeze.json) 会拒绝使用被替换的状态。

## 从头训练和评估

以下操作会生成实验数据。使用新的工作副本，保留上游模型、所有源码、影片模板和两份 shots.json，令副本的 p112/run 为空。每行确认成功后再执行下一行。主训练单进程调度 7 个仿真工作进程，随机种子 112045。训练后先用开发集选模，随后跑留出集。正式计时单独进行，避免同时渲染或训练。

~~~powershell
& $sim -B p112/fit112.py 5
& $sim -B p112/train112.py --workers 7 --generations 16 --pop 8 --batch 4 --valid 14 --sigma .52 --interval 4
& $sim -B p112/cases112.py
& $sim -B p112/select112.py 4
& $sim -B p112/evaluate112.py 5 baseline previous
& $sim -B p112/evaluate112.py 4 new extra
& $sim -B p112/evaluate112.py merge
& $sim -B p112/summary112.py
& $sim -B p112/live112.py --benchmark
& $sim -B p112/live112.py --viewer --rehearse --seed 8212025
& $sim -B p112/range112.py 4
& $sim -B p112/range112.py finish
& $sim -B p112/support112.py 4
& $sim -B p112/support_eval112.py 6
& $sim -B p112/live_extra112.py
& $sim -B p112/repeat112.py
~~~

归档的 extra_speed.json 保存预加载改动之前的观测。当前代码在计时前分配踝部模型，复跑时不会特意制造旧延迟。计时随机器负载变化。主面板与附加实验分开报告，详见 [研究记录](README.md) 和 [逐项统计](RESULTS.md)。

## 重建回放与归档

在工作副本中按下列顺序重放已选场景、核对轨迹、编码 MP4、建立离线页及 Blender 场景。重新训练后若结果变化，需先复核镜头选择和文案是否仍与新数据相符。归档脚本使用排他创建，已有同名 ZIP 时停止。

~~~powershell
& $sim -B p112/record112.py
& $sim -B p112/record112.py --range
& $sim -B p112/film/cinema112.py
& $sim -B p112/film/cinema112.py --range
& $sim -B p112/film/web112.py
node p112/film/verify_web.cjs
& $sim -B p112/bake112.py
& 'D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe' -b --factory-startup -t 3 --python-exit-code 1 -q -P p112\blender112.py
& $sim -B p112/check112.py
& $sim -B p112/archive112.py
& $sim -B p112/smoke112.py --archive
~~~
