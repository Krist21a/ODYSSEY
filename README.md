# ODYSSEY ｜ 让人形机器人在无人遗迹中自主探索

人类消失十二年后，一台 Unitree G1 独自进入 ASTERIA 倒悬之城。地面可能失稳，吊索仍承受着部分货箱重量。机器人怎样走到货箱前，判断它有多重，并决定是直接接住、借助托架，还是放弃操作？

**ODYSSEY 研究人形机器人如何通过动作获取物理信息，再用这些信息做出更安全的全身动作。** 我们用 MuJoCo 做可重复的动力学实验，用 Blender 构建遗迹和回放仿真轨迹。目前已分别验证平地运动和一维货箱试探。遗迹自主探索是长期目标，尚未接入实机。

[观看 31 秒对比视频](training/p16/run/eval/G1_P16.mp4) · [查看实验与复现方法](training/p16/README.md) · [查看 ASTERIA 场景](ASTERIA/README.md)

![G1 遭遇后向推力后，三种控制策略的仿真对照](training/p16/run/eval/G1_P16.png)

## 已经做到了什么

- **受推后迈步恢复。** 在 64 组相同随机推力下，同一反馈控制器关闭迈步时恢复 38 次，允许自适应双步时恢复 59 次。手工双步控制恢复 55 次，现有证据还不足以确认学习策略优于手工双步。视频最后保留了一次失败。
- **短程行走和转向。** 慢走、直行、原地左右转和左右弧线各测 8 次，训练策略与手工步态均通过 48/48。测试在平地上进行，每次速度指令持续 4.4 秒。转身仍有足滑，行进中受推尚未联合训练。
- **主动试探货箱。** 2 kg 和 5 kg 的吊挂货箱静止时都需要 6 N 支撑力。以 0.4 m/s² 向上加速时，支撑力分别变为 6.8 N 和 8.0 N。该结果来自独立的一维台架，使用额外模拟的腕力信号。G1 双臂接货仍待验证。

P1.6 用 CMA-ES 优化反馈控制参数，共 171 代、1,328,660 个训练控制步。仓库保留了 [1,360 个评测回合](training/p16/run/eval/episodes.csv) 和[轨迹复核记录](training/p16/run/eval/audit.json)。P1.5 的站立 PPO 保留为历史对照。

## 接下来要验证什么

| 研究阶段 | 要做的实验 | 如何判断进展 |
|---|---|---|
| 连续运动 | 把走、转、受推恢复和重新出发串成一次任务，再从空地进入遗迹首区 | 检查路线完成率、恢复后方向误差、足滑和跌倒 |
| 双臂交接与工具 | 加入吊钩和托架，先验证知道真实质量能否选出优于固定动作的方案 | 在相同交接状态下，只改变机器人是否保留试探历史，比较安全完成率和事故率 |
| 自主探索 | 让机器人选择是否试探、试探几次、何时借助工具或拒绝操作 | 比较不同未知货物下的完成率、耗时和失托次数 |
| 旋转环境与多机协作 | 分开检验低重力、旋转舱和双机搬运，再组合任务 | 测量旋转引起的偏移、双机同步误差和通信延迟的影响 |

核心交接实验的目标是安全完成率提高至少 5 个百分点，配对 95% 区间下界大于 0，同时事故率差的单侧 95% 上界不超过 +2 个百分点。详见[实验规范](p0/protocol.csv)。

## 如何查看成果

克隆后用本机浏览器打开 `training/p16/run/eval/replay.html`，可逐帧查看 12 组对照。用 Blender 打开 [G1_P16.blend](training/p16/run/eval/G1_P16.blend) 可查看三维轨迹。仅观看回放无需安装 Python。

| 入口 | 内容 |
|---|---|
| [ASTERIA](ASTERIA/README.md) | 倒悬之城、交互地图、Blender 场景 |
| [研究路线](training/PLAN.md) | 实验假设、对照、阶段目标与判据 |
| [P1.5 复现](training/README.md) | 环境配置、站立训练、断点续训、回放 |
| [评测报告](training/runs/trial/eval/report.md) | 168 个回合，常重力下训练策略和固定站姿均恢复 8/24 次 |
| [P2a 台架](training/probe/README.md) | 一维载荷试探、GRU 与负对照 |

### 版本管理

`main` 保存阶段成果。`v0.1.5` 固定首轮站立基线，`v0.1.6` 固定迈步、短程行走和转向实验。新实验使用独立运行目录，保留脚本、配置、种子、评测和回放，方便跨版本比较。

## 早期原型 ｜ P0＋P1

**先看效果**　双击 [index.html](index.html)，用本机 Edge 或 Chrome 打开。项目不需要联网，原文论文链接除外。压缩包请完整解压后打开。浏览器如果只显示文本，可以直接打开 [10 秒静音短片](media/ODY01.mp4)、[4K 全身镜头](media/Cargo03.png)、[4K 近景](media/FirstLight.png) 和 [P0 研究计划](p0/plan.html)。

**进入场景**　双击 [打开原型.cmd](打开原型.cmd) 使用本机 Blender 4.5.18 LTS，也可从 Blender 打开 [ASTERIA_ODY01.blend](blender/ASTERIA_ODY01.blend)。如果电脑上有其他项目正在编辑，建议在新窗口打开。贴图已打包。播放与编辑无须插件、模型权重或 Python 环境。

## 01　Blender 工作台

初始视图为 01 号摄影机。空格播放，数字小键盘 0 切换相机视图，F12 输出当前帧。初始实体着色便于编辑，Cycles 渲染可以看到地球、金属和光照。在「场景属性 → 摄像机」中选择机位。第三方机器若无法启用 OptiX，请改用 CPU 并将降噪器改成 OpenImageDenoise。开机脚本只负责定位 Blender，不会自动运行模拟或渲染。

|摄影机|推荐帧|镜头用途|成图|
|---|---|---|---|
|01 CARGO-03|150|箱子与双脚同框的交接构图|[3840 × 2160](media/Cargo03.png)|
|02 OPTICS|48|双目、天线、外壳磨损和橙色识别环|[2560 × 1440](media/Optics.png)|
|03 ODY-01|94|抬臂检查姿态|[2560 × 1440](media/Inspection.png)|
|04 ASTERIA|53|轨道站货运舱与地球弧面|[3200 × 1800](media/Asteria.png)|
|05 REACH|149|双臂前伸与吊具间的间距|[2560 × 1440](media/Readiness.png)|
|06 TERMINATOR|94|肩甲、面罩与地球边缘光|[3840 × 2160](media/FirstLight.png)|

**编辑结构**　01 集合含 30 个刚体的世界坐标位姿空物体。02 为 G1 机械件，03–05 为 ODY-01 的头部、护甲与执行器外观，06–09 为甲板、舷窗、设备与吊轨，10–12 为灯光、相机与地球。只改外观时对相应父节点下的网格使用局部坐标。头部随胸廓转动，没有独立颈部执行器。内部的 START HERE 文本说明动画组织方式。

**时间轴**　帧 1、46、88、143、198、241 标记站立、准备、检查、前伸、收臂、回位。t = (帧号 − 1) / 25 秒。场景保留帧 251 作为 10.00 s 末态。短片输出帧 1–250，总长正好 10 秒，1280 × 720，25 fps，H.264。四次摄影机运动和切机由 [finish.py](blender/finish.py) 在内存中设定，原始工程保持自由选机位。

## 02　可以相信的物理结果

G1 原版自由基座，29 个关节位置伺服，动力学总质量约 33.34 kg。空手由五次插值给定目标角，足部正常接触地板。9 个确定性工况包含原地站立、标准动作、均匀低重力，以及动作中沿水平 x 正负方向的 2、4、7 N·s 冲量。当前没有训练模型、主动恢复策略、行走、手指控制、接触货箱或硬件测试。装甲、吊具和舱内设备为可编辑视觉模型。场景的尺度与物理接触间距仍需在 P2 校准。

|文件|内容|
|---|---|
|[总体方案](p0/plan.md) · [阅读版](p0/plan.html) · [实验矩阵](p0/protocol.csv)|世界设定、10 篇研究、H1–H4、分叉对照、样本量起点与停止条件|
|[控制与自检](p1/commission.py) · [结果](p1/validation.json)|模型锁定、伺服目标、500 Hz 求解、自检阈值、9 个工况和文件校验值|
|[测量](p1/telemetry.csv)|标准动作 5,001 行，含首尾点。力为足底法向合力。踝点水平漂移是位移代理量。|
|[目标角](p1/commands.csv) · [位姿](p1/motion.npz)|25 Hz 记录 251 帧。关节单位 rad，位置 m，姿态四元数 wxyz。NPZ 的 body 含 world 和 30 个运动刚体。|
|[Blender 回读](checks/blender.json)|251 帧 × 30 个刚体的世界坐标变换误差、打包纹理、物体与摄影机清单|

## 03　复核与复现

双击 [复核物理.cmd](复核物理.cmd) 会只读复算 9 个工况并检查记录。下列 PowerShell 命令的起始位置为项目目录。使用旁边已有的隔离环境。对其他机器，等价环境为 Python 3.12、mujoco 3.3.7、numpy 2.2.6。需要封装视频时另用 imageio-ffmpeg 0.6.0。静态阅读器已经生成，仅改动后重建阅读器时才需要 Markdown 3.4.1。

```powershell
$sim = '..\26_ECHO\.sim\Scripts\python.exe'
$bl = 'D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe'
& $sim -B p1\replay.py --check
& $sim -B checks\audit.py
& $bl -b --factory-startup --python-exit-code 1 -q blender\ASTERIA_ODY01.blend -P blender\finish.py -- verify
```

去掉 replay.py 命令中的 --check 可以打开 MuJoCo 原始 G1 的姿态回放窗口。它只回放位置，不能用窗口里重新算出的速度或力替代实测 CSV。最后一条命令会刷新 checks/blender.json。若移动项目，启动脚本找不到本机路径时可直接用对应软件打开文件。

**可选重建**　以下命令仅供修改后重新输出，依次会替换记录、工程和对应介质。先另存自己的改动，尤其是 .blend。film 会复用 work/dailies 中已有帧，修改动画后请把旧的 dailies 文件夹另行归档。视频生成脚本按本机 NVIDIA OptiX 环境编写。重新构建不会启动训练。

```powershell
& $sim -B p1\commission.py
& $bl -b --factory-startup --python-exit-code 1 -P blender\build.py -- save
& $bl -b --factory-startup --python-exit-code 1 -q blender\ASTERIA_ODY01.blend -P blender\finish.py -- verify stills film
& $sim -B blender\encode.py
& 'D:\SimTools\Anaconda3\python.exe' -B checks\publish_local.py
```

## 04　来源

G1 关节、机械结构与基础网格来自 [Google DeepMind MuJoCo Menagerie 指定版本](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_g1)，版权归 Unitree Robotics，见 [BSD 三条款许可](assets/unitree_g1/LICENSE) 与[原始文件校验值](assets/sources.json)。ODY-01 视觉设计保留其骨架。第二套动力学模型、实机认证与独立颈部自由度不在当前交付内。

地球表面采用 [NASA GSFC / SVS Blue Marble](https://science.nasa.gov/svs/blue-marble-a-seamless-image-mosaic-of-the-earth-wms/) 的 [2048 像素纹理](assets/earth_source.txt)。原始影像制作信息见 [NASA Earth Observatory](https://science.nasa.gov/earth/earth-observatory/the-blue-marble-true-color-global-imagery-at-1km-resolution/)。Reto Stöckli 与 Robert Simmon，NASA Goddard Space Flight Center。大气辉光、云层和星空为 Blender 场景效果。项目与素材提供方没有背书关系。
