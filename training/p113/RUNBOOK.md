# P1.13 本机操作

[主片和章节](film/index.html) · [单独的步宽实验](film/transfer/G1_Transfer.mp4) · [三维回放](film/replay.html) · [研究记录](README.md)

## 直接操作

双击 [PLAY_G1.cmd](PLAY_G1.cmd)，在 MuJoCo 仿真窗口里按 W 走，A、D 转向，S 停车。0 自然摆臂，1、2 右左示意，3、4 右左前探，5 展臂，6 前倾，7 收拢。I、K、J、L 分别沿世界坐标 +X、−X、+Y、−Y 施加 45 N 持续 100 ms 的推力。Esc 退出。手动模式没有未来命令预告。

在 27_ODYSSEY 的 training 目录以 PowerShell 运行。每次演示任选一行，关闭窗口后可切换。依次为按键自动检查、主片单推、七段动作、三次受推、密集三推、下坡、附加高度图台阶、直行步宽实验、专项增益实验。

~~~powershell
.\p113\PLAY_G1.cmd --check
.\p113\PLAY_G1.cmd --preset
.\p113\PLAY_G1.cmd --hands
.\p113\PLAY_G1.cmd --triple
.\p113\PLAY_G1.cmd --burst
.\p113\PLAY_G1.cmd --slope
.\p113\PLAY_G1.cmd --height
.\p113\PLAY_G1.cmd --transfer
.\p113\PLAY_G1.cmd --rapid
~~~

## 只读核验与复跑

本机采用相邻 26_ECHO 的 Python 3.12.3 环境，NumPy 2.2.6、MuJoCo 3.3.7、Pillow 11.3.0 与 imageio-ffmpeg 0.6.0。网页控制脚本用 Node.js，Blender 工程使用 4.5.18。ZIP 含实验源码、机器人、上游策略、真人记录、训练状态与回放文件。移动后保持目录层级不变，将 $sim 指向匹配的解释器。压缩包未内置解释器、Node.js 或 Blender。

~~~powershell
$sim = '..\..\26_ECHO\.sim\Scripts\python.exe'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
& $sim -B p113/check_control.py
& $sim -B p113/check113.py
& $sim -B p113/blend13/check_flow.py
& $sim -B p113/film/cinema113.py --check
& $sim -B p113/film/transfer/transfer113.py --check
node p113/film/verify_web.cjs
& $sim -B p113/smoke113.py --archive
~~~

最后一条在 training 上一级寻找 ASTERIA_G1_P113.zip，临时解压、核验 SHA-256 清单，独立复跑 9113019 的受推及无推轨迹，再检查控制器和完整解码两支影片。未持有 ZIP 时可去掉 --archive 测试最小工作副本。

~~~powershell
& $sim -B p113/live113.py --seed 9113019 --policy p113
& $sim -B p113/live113.py --seed 9123000 --policy p112 --unpaced
& $sim -B p113/live113.py --seed 9760000 --policy transfer --viewer
& $sim -B p113/live113.py --seed 9164007 --policy height --viewer
& $sim -B p113/train113.py --workers 1 --generations 0 --pop 8 --batch 4 --valid 12 --sigma .57 --interval 4 --resume
& $sim -B p113/train_rapid.py --workers 1 --generations 0 --pop 6 --batch 4 --valid 12 --sigma .71 --interval 4 --resume
~~~

默认无窗口按 20 ms 调度。--unpaced 取消等待，--viewer 显示窗口。零代续训检查可恢复状态。在独立副本中把 0 替换为要增加的代数即可继续优化。原有模型锁定了训练状态、规格及代码散列，续训后的候选需要新目录重新选型和评测。

## 从头复现

请在工作副本中进行。保留上游文件，保持 p113/run 为空，并保留 film 中的模板和镜头计划。先检查开发与验证脚本，选型冻结后再进行主测试。原录像解说与镜头依赖当前结果，参数或依赖变化后须核对内容。预案、原始统计、开发数据和实际运行命令均保留。

~~~powershell
& $sim -B p113/core113.py
& $sim -B p113/fit113.py 5
& $sim -B p113/train113.py --workers 8 --generations 12 --pop 8 --batch 4 --valid 12 --sigma .57 --interval 4
& $sim -B p113/freeze113.py 8
& $sim -B p113/evaluate113.py 5 baseline previous
& $sim -B p113/evaluate113.py 9 new height
& $sim -B p113/evaluate113.py 7 extra
& $sim -B p113/evaluate113.py merge
& $sim -B p113/summary113.py
& $sim -B p113/train_rapid.py --workers 5 --generations 8 --pop 6 --batch 4 --valid 12 --sigma .71 --interval 4
& $sim -B p113/burst_eval.py 8
& $sim -B p113/human13/analyze.py
& $sim -B p113/weight13/study.py screen
& $sim -B p113/weight13/study.py refine
& $sim -B p113/weight13/validate.py freeze
& $sim -B p113/weight13/validate.py test
& $sim -B p113/live113.py --benchmark
& $sim -B p113/live113.py --viewer --rehearse --seed 9113001
~~~

计时实测与负载相关。复现时建议单独计时。手势、步宽与地形模块各自的开发方案见 [手势](blend13/README.md)、[步宽](weight13/README.md)、[地形](terrain13/README.md)。重新构建影片和 Blender 工程时，保留原有相对路径，避免覆盖原始媒体。

~~~powershell
& $sim -B p113/record113.py 4
& $sim -B p113/record_transfer.py
& $sim -B p113/film/cinema113.py
& $sim -B p113/film/web113.py
& $sim -B p113/film/transfer/transfer113.py
& $sim -B p113/bake113.py
& 'D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe' -b --factory-startup -t 3 --python-exit-code 1 -q -P p113\blender113.py
& $sim -B p113/check113.py
& $sim -B p113/archive113.py
& $sim -B p113/smoke113.py --archive
~~~

归档脚本不会覆盖同名 ZIP。校验脚本固定了本次运行的训练步数、样本数、选片与 Blender 帧数，变更实验设计后请为新实验单独维护预期值。
