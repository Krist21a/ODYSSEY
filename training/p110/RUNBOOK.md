# P1.10 本机复现

在 27_ODYSSEY 的 training 目录中运行。已有归档含原 G1 网格与 XML、训练参数、策略和必要的旧版依赖。运行环境为 Windows、Python 3.12、NumPy 2.2.6、MuJoCo 3.3.7、Pillow 11.3、imageio-ffmpeg 0.6 和 Blender 4.5.18 LTS。此次使用 CPU 多进程。Blender 仅用于离线回放，模拟器和训练都不依赖它。

## 推理与核验

~~~powershell
$sim = '..\..\26_ECHO\.sim\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $sim -B p110/check110.py
& $sim -B p110/diagnostics/check.py
& $sim -B p110/film/cinema110.py --check
~~~

从其他路径解包时将 $sim 指向相同版本依赖的解释器。归档位于工程根目录时可以执行 `p110/smoke110.py --archive`，临时解压并验证每个文件，复跑 5812209 的有推和无推两条轨迹。单个工作进程使用自己的模拟器缓存，进程内依次运行回合。跨平台、不同数值库版本或更改求解器后不保证散列逐位相同。

~~~python
import sys
sys.path.insert(0, 'p110')
from common110 import run, load, TEST, summarize
from diagnostics import assess, no_push
s = next(s for g, c, s in load(TEST/'specs.json') if s['seed'] == 5812209)
for name in ('p18', 'p19', 'p110'):
    actual = run(name, s)
    baseline = run(name, no_push(s))
    print(name, summarize(actual)['reason'], assess(actual, baseline))
~~~

[推理入口](release110.py)每个回合新建 Controller，act(view, v, w, cue) 返回 29 个关节相对 stand 的目标角。view 只有 dt 和只读的 data.qpos、data.qvel。输入包含仿真器无噪基座位置、姿态和速度。策略以 50 Hz 采样，10 个 2 ms 内步构成一次控制。每次预测都使用来自原 XML 的独立名义模型，摩擦系数固定为 0.60。没有硬件接口。请勿把受推试算时间当作实机可用的控制周期。

## 训练与续训

如下命令复现最终使用的实验。在一个新实验副本中保留 p110 源文件、动捕以及全部旧依赖，将输出根目录 p110/run 留空。已有结果可用另一个 --id 进行单次训练，不影响发布权重。工作进程数可调低，不会改变进化采样顺序。12 个进程复制模型时内存不足，最终使用 8 个进程和共享只读模板。

~~~powershell
& $sim -B -u p110/fit110.py --id capture --workers 8 --generations 24 --batch 5 --pop 10 --sigma .57 --valid 16 --interval 4
& $sim -B -u p110/screen110.py panelA 8 36 initial repeat reactive p19 p18 foot
& $sim -B -u p110/lock110.py
& $sim -B -u p110/assess110.py 8
& $sim -B -u p110/gallery110.py --run
& $sim -B -u p110/tables110.py
& $sim -B -u p110/ablate110.py 5
~~~

[优化器状态](run/capture/state.npz)保留均值、协方差、进化路径、噪声尺度、最佳参数、累计步数和随机数发生器状态。为上述 fit110.py 命令追加 --resume 并把 --generations 改为需要新增的代数，可从完整代边界恢复。0 代只读取验证。优化器会检查关键代码和依赖散列，训练已有目录默认拒绝覆盖。入选的是开发验证第 16 代的最佳参数，训练在第 24 代结束。[训练记录](run/capture/progress.jsonl)和[实验配置](run/capture/config.json)可查。训练种子区间 5010000–5269999，内部验证 5310000–5319999，选型 5410000–5410035，独立测试为 5779100、5782200、5812200 起的三个区间。

锁定脚本封存选型、控制代码、诊断定义和 201 条试验规格。评测时每条主回合输出一条 JSONL，同一副本中中断可续跑。归档保留最终 JSON 和 CSV，不打包中间流水。更改参数后应使用新的输出目录重新选型与评测。消融仅在封存后做分析，结果不反馈到选型。用于早期调试的受推种子 2884501、4776113 仅作为历史样例和回归，不计入 120 组新受推测试。

## 回放与 Blender

~~~powershell
& $sim -B p110/stumble110.py
& $sim -B p110/film/cinema110.py
& $sim -B p110/film/web110.py
node p110/film/verify_web.cjs
& $sim -B p110/bake110.py
& 'D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe' -b --factory-startup -t 3 --python-exit-code 1 -q -P p110\blender110.py
~~~

仅查看无需执行命令。视频和网页保留真人骨架。视频正常速度每两帧仿真状态采样一帧，半速每帧保留，章末有短暂停留，跌倒后显示最后观测帧。7 组独立场景合成 10 章。交互页可逐帧、俯视、跳到受推或判定的落脚点，WebGL 图形依赖本机浏览器。

Blender 采用 6 个三机回合独立时间轴，打开在第 134 帧的受推调整落地时刻。每秒 50 帧，一帧对应一个控制周期。橙色十字标注终点，P1.10 触地后青色小框表示实际落点，紫色小框表示同策略无推时的匹配落点。机器人各自只做固定展示平移、旋转，终止后的位姿保持。工程保存了连杆位姿和时间轴标记，不包含人体骨架。中文字体轮廓转换为网格，保存时若有字体绝对路径警告，以渲染校验图为准。

## 归档

~~~powershell
& $sim -B p110/archive110.py
& $sim -B p110/smoke110.py --archive
~~~

归档脚本拒绝覆盖已存在的 ZIP。分发文件使用相对于工程根的路径，内置 SHA256.json。请同时保留 Unitree 许可、CMU 及各上游数据的来源和使用说明。
