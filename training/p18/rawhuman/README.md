# 真人参考数据 · CMU 全身动捕

这里保留来自 CMU Graphics Lab Motion Capture Database 的 9 段真人动捕，其格式为 Bruce Hahne 2010 年转换的 MotionBuilder BVH。原始采集系统的光学标记和原始 ASF/AMC 未单独下载。BVH 由 [una-dinosauria 镜像的固定提交](https://github.com/una-dinosauria/cmu-mocap/tree/09a07f54f3bbb58797325f009282d0b2048a2871) 获取。仅有数字动作和来源资料，无音频、图像或视频。去除每段的单帧校准姿态后合计 6,320 帧，按 120 Hz 计约 52.67 秒。9 个 BVH 共 4,792,550 字节。

## 来源和许可

- [CMU 官方数据库与使用条款](https://mocap.cs.cmu.edu/) 支持研究使用和将数据纳入商业产品，禁止直接转售数据，改换文件格式后也适用。发表论文时，CMU 希望收到论文引文，并希望在致谢中说明来源和资助。
- 第三方 BVH 转换作者 Bruce Hahne 声明其转换没有额外使用限制。作者随数据附带的说明和原有署名见 [READMEFIRST.txt](READMEFIRST.txt) 的 USAGE RIGHTS 段落。直接转售的限制以 CMU 现行原始条款为准。
- 建议署名为 Carnegie Mellon University Graphics Lab Motion Capture Database, mocap.cs.cmu.edu, NSF EIA-0196217. BVH conversion by Bruce Hahne, cgspeed, 2010.
- [源文件清单与 SHA-256](records.json) 保存各段的 CMU 官方页面、固定下载 URL、原始文件字节数和散列值。[镜像动作索引](cmu-mocap-index-text.txt) 保留动作名。[验证记录](verification.json) 另含两个来源说明文件的下载地址和散列、经验证的周期区间和站姿窗口。

## 动作与相位

| CMU 编号 | 姿态帧数 | 动作说明 | 用途与局限 |
|---|---:|---|---|
| [07_04](https://mocap.cs.cmu.edu/search.php?subjectnumber=7&trinum=4) | 449 | 慢走 | 左脚最前帧 60、236、407，约 83 步/分钟 |
| [07_05](https://mocap.cs.cmu.edu/search.php?subjectnumber=7&trinum=5) | 517 | 慢走 | 左脚最前帧 36、230、413，约 77 步/分钟 |
| [08_04](https://mocap.cs.cmu.edu/search.php?subjectnumber=8&trinum=4) | 484 | 慢走 | 左脚最前帧 43、201、360，约 91 步/分钟 |
| [16_27](https://mocap.cs.cmu.edu/search.php?subjectnumber=16&trinum=27) | 243 | 向左转约 90° | 实测根航向变化约 +84.6° |
| [16_29](https://mocap.cs.cmu.edu/search.php?subjectnumber=16&trinum=29) | 282 | 向右转约 90° | 实测根航向变化约 −104.0° |
| [16_33](https://mocap.cs.cmu.edu/search.php?subjectnumber=16&trinum=33) | 285 | 慢走后停下 | 末尾 48 帧可用于停稳后姿态 |
| [82_08](https://mocap.cs.cmu.edu/search.php?subjectnumber=82&trinum=8) | 1,699 | 静立后起步 | 第 60 至 899 帧可用于静立，之后开始起步 |
| [113_21](https://mocap.cs.cmu.edu/search.php?subjectnumber=113&trinum=21) | 1,367 | 站立 | 有明显重心前后移动，适合检查原地晃动 |
| [131_01](https://mocap.cs.cmu.edu/search.php?subjectnumber=131&trinum=1) | 994 | 起步、行走、停下 | 中间有明显非稳态姿态，不建议提取常规步行周期 |

三段慢走中，07_04 和 07_05 共用同一个受试者编号。CMU 提醒，同一人员也可能被分配不同编号，不能按文件数推断独立受试者数量。三段实际根水平速度中位数约 0.91、0.94、1.03 m/s。用于更慢、更小的机器人时需要重新定时和调整步幅。

## 坐标、时间和姿态

- [CMU FAQ](https://mocap.cs.cmu.edu/faqs.php) 给出的原 ASF/AMC 单位换算为 0.0254 / 0.45 米。此 BVH 转换采用保留原长度数值的假设，使用相同比例。三段慢走根部高度中位数为 0.905 至 0.943 米，脚趾高度的第 5 百分位约 −2.1 至 +1.5 厘米，用于检查量级。这里没有独立测量的体尺。地面标定、趾部噪声和骨段估计会影响绝对高度。
- 根据 BVH 声明顺序逐节点右乘旋转矩阵，依次为 Z、Y、X，角度换算为弧度。子节点位置由父节点位置、父节点旋转和骨段静态偏移计算。BVH 的 +Z、+X、+Y 分别映射为新坐标的 +x、+y、+z，校准姿态下依次指向前、左、上。保留右手系。原始世界轨迹没有对齐起点，实际朝向以每帧的骨盆转角为准。
- 每个 NPZ 的 names 列出 17 个关节点，其中左、右肩采用 LeftArm、RightArm 的骨段原点，腕采用 LeftHand、RightHand，趾使用 ToeBase，胸使用 Spine1，头使用 Head。完整映射见 records.json。头部为骨架关节点，不能直接当作相机或眼睛位置。
- world、local、local_full 均为 [T,17,3]，单位为米。local 逐帧去除根平移与骨盆航向，保留俯仰和侧倾，x 向前、y 向左、z 向上。local_full 逐帧去除根部全部旋转，适合相对肢段分析。world_R 与 root_R 为世界坐标系下的关节旋转和根旋转矩阵，yaw 为展开的骨盆航向，弧度制，向左为正。root 为世界坐标下的骨盆位置。
- BVH 首帧是转换者添加的 T 姿校准帧，单独保存为 tpose。NPZ 的运动帧 0 对应 BVH 按零起算的第 1 帧，逐帧映射见 source_frame。time 从 0 开始，单位秒，fps 为 120，未重采样。秒数按 T/120 统计，首末帧的采样时间差为 (T−1)/120。
- extrema 记录踝部前后间距经高斯平滑后的局部极大分离事件，第一列为 NPZ 零起算帧号，第二列为 +1 左脚在前或 −1 右脚在前。平滑标准差为 5 帧，最小分离 0.125 米，同侧峰值间隔大于 0.46 秒。步频取相邻交替事件有效间隔的中位数换算。该事件用于定位相位，不是实测脚底着地。转身、起停和原地动作的估算不宜当作稳态步频。

## 复跑与核验

在本目录用 Python 3.12 和 NumPy 2.2.6 执行。两个脚本仅读取同目录的本地数字数据。第一次只做检查可直接运行 verify.py。需要重新生成 NPZ、records.json 后再复核时，依序执行以下命令。

~~~powershell
$sim = '..\..\..\..\26_ECHO\.sim\Scripts\python.exe'
& $sim -B extract.py
& $sim -B verify.py
~~~

verify.py 比对 BVH 散列，重新计算各 NPZ 数组并逐值验证，检查骨段长度、旋转正交性、坐标变换可逆性、左右侧、采样周期和三段慢走的交替事件。重新生成前保留 records.json 作为原始散列基准。反馈、拟合和 G1 仿真由上级工程管理。
