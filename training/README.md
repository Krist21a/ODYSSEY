# ASTERIA ｜ G1 第一次站立与受扰恢复训练

[开发计划](PLAN.md) · [三策略同步回放](runs/trial/eval/replay.html) · [Blender 工程](runs/trial/eval/paired.blend) · [评测表](runs/trial/eval/report.md) · [货箱试探](probe/README.md)

**本轮完成了真实的 PPO 参数更新和断点续训，尚未观察到确认恢复率提升。** 全程为本机无窗口 MuJoCo 仿真。只训练空地上的站立和推力恢复。未连接硬件，未训练行走、抓取或地图导航。原版 [G1](../ASTERIA/assets/unitree_g1/g1.xml) 和已有美术工程保持原样。

## 先看这几组回合

在浏览器打开回放，按重力和种子选组，拖动时间条。三列依次为固定站姿、初始化网络、训练后网络。Blender 4.5.18 回放从 15 条 MuJoCo 轨迹还原 G1 网格的逐帧位置和朝向，50 帧/秒。三列仅作空间平移，提前终止后保持末帧。共 928 帧。

| 起始帧 | 重力 m/s² | 种子 | 观察重点 |
|---:|---:|---:|---|
| 1 | 9.81 | 900000 | 推力从 0.76 s 开始，冲量为 5.045 N·s。三组分别在 2.38、2.40、2.46 s 跌倒 |
| 125 | 9.81 | 900007 | 三组均能恢复，比较推力结束后的姿态和足部接触 |
| 326 | 4 | 900008 | 只有训练后没有跌倒，到 4 s 仍未确认恢复 |
| 527 | 4 | 900016 | 只有训练后恢复，用时 0.76 s |
| 728 | 4 | 900020 | 两个对照均恢复，训练后未跌倒但未确认恢复 |

两档重力分别评测 24 组受扰和 4 组无扰，每组共用初始姿态与推力计划。种子为 900000–900027。无扰均为 4/4 存活。9.81 m/s² 下，三策略确认恢复均为 8/24。4 m/s² 下，训练策略存活 6/24，固定和初始均存活 4/24，三策略确认恢复均为 4/24。低重力只用于 G1 迁移评测。试跑只有一个训练种子。

[逐回合记录](runs/trial/eval/episodes.csv) 和 [统计口径](runs/trial/eval/report.md) 包含跌倒、超时、确认恢复耗时和足滑估计。重新推理并复算 168 回合、25,667 控制步，qpos、qvel、目标和动作最大绝对误差均为 0。另见 [复算记录](runs/trial/eval/validation.json) 和 [Blender 网格变换抽检](runs/trial/eval/bake_check.json)。

## 训练设置

- 自由基座以 stand 关键帧为参考，物理步长 2 ms，控制步长 20 ms，最长 4 s。初始化带抖动，躯干受随机时刻和方向的水平推力。策略无法读取推力日程。使用理想投影重力，尚未模拟姿态估计误差。
- 93 维观测含关节相对位置、关节速度、机体角速度、投影重力和上次动作。8 维动作由固定映射展开至 29 个目标偏置，限幅 ±0.07 rad 并应用 XML 控制范围，双臂保持站姿。该映射限制主动迈步能力。
- PPO 每轮采集 16 × 128 个控制步。24 轮合计 49,152 个环境步、491,520 个物理步和 760 次优化器更新。每轮因 KL 约束最多做 32 次优化。初始到最终策略参数的 L2 差为 1.268。训练循环累计约 29 秒，未计启动、评测和渲染。
- [参数与代码指纹](runs/trial/config.json) · [训练日志](runs/trial/progress.jsonl) · [重启记录](runs/trial/resume.jsonl) · [第 47,104 步](runs/trial/step_47104.pt) · [最终训练快照](runs/trial/latest.pt) · [NumPy 推理权重](runs/trial/latest.npz)。完整快照保留策略、价值网络、优化器、归一化、随机状态及仿真实例。第 23 轮停机并重启后观测逐项一致，随后增加了 2,048 步及 32 次优化。最终 NumPy 导出与 Torch 对照最大偏差为 2.98×10⁻⁸。

## 在这台电脑复现

工作目录为 27_ODYSSEY\training。两个已有 Python 环境经本机标准输入输出交换数据，避开 Python 3.11 环境的 MuJoCo DLL 加载错误。仿真使用 Python 3.12.3、MuJoCo 3.3.7 和 NumPy 2.2.6，学习器使用 Python 3.11.7、PyTorch 2.8.0+cu126 和 NumPy 2.2.6。RTX 4060 Laptop 可用，这次小网络使用 CPU，仿真 8 线程，学习器 1 线程。无需 Gymnasium。归档不含 Python、虚拟环境、Blender 或显卡驱动。换机器时保留目录结构，按实际路径设置两个解释器。

以下为 PowerShell 复现命令。已完成的首轮用 runs/trial，下面使用全新目录 runs/repeat 以便保留首轮。每次只启动一份 PPO。独立核验原始记录只需运行环境变量部分和最后一条核验命令。

~~~powershell
Set-Location -LiteralPath 'D:\工程仿真实践作业\27_ODYSSEY\training'
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$sim='..\..\26_ECHO\.sim\Scripts\python.exe'
$train='..\..\26_ECHO\.venv\Scripts\python.exe'
& $sim -B -u test_env.py
if ($LASTEXITCODE -ne 0) { throw '环境自检未通过' }
& $train -B -u ppo.py --sim $sim --run runs/repeat --updates 23 --seed 272087 --lanes 16 --workers 8
if ($LASTEXITCODE -ne 0) { throw '首段训练未完成' }
Copy-Item -LiteralPath runs\repeat\latest.pt -Destination runs\repeat\step_47104.pt
Copy-Item -LiteralPath runs\repeat\latest.npz -Destination runs\repeat\step_47104.npz
& $train -B -u ppo.py --sim $sim --run runs/repeat --resume --updates 1
if ($LASTEXITCODE -ne 0) { throw '续训未完成' }
& $sim -B -u evaluate.py --run runs/repeat --n 24
& $sim -B -u verify_traces.py --run runs/repeat
& $sim -B -u verify_traces.py --run runs/trial
~~~

若从现有第 49,152 步继续，先复制首轮的配置、日志和模型到空目录，不携带旧评测。使用上述解释器变量。此处示例额外训练一轮，开发评测使用另一组种子。代码和资产指纹改变时重新开实验。

~~~powershell
New-Item -ItemType Directory -Path 'runs\continued' -ErrorAction Stop
Get-ChildItem -LiteralPath 'runs\trial' -File | Copy-Item -Destination 'runs\continued'
& $train -B -u ppo.py --sim $sim --run runs/continued --resume --updates 1
if ($LASTEXITCODE -ne 0) { throw '续训未完成' }
& $sim -B -u evaluate.py --run runs/continued --n 24 --seed 910000
~~~

首轮 Blender 重建脚本选取上表五组种子，画面标签对应第 49,152 步。以下命令将重建首轮的派生文件。P2a 的命令、负对照和一次打乱标签后的异常记录在[台架说明](probe/README.md)中。

~~~powershell
& $sim -B -u bake_poses.py
& 'D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe' -b --factory-startup -t 6 --python-exit-code 1 -q -P paired_blender.py
~~~
