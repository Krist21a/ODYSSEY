# ODY-01　/　VESPER 夜隼　/　视觉提案 V.02

打开 [index.html](index.html) 查看夜隼，横向拖动机身，或点“自动旋转”。展示页与 72 张转台图在本地运行。请将压缩包完整解压后打开。两个 Blender 文件都可以独立打开。

**推荐主型**　B 夜隼。用后掠侧翼在侧视图中标出朝向，用从两侧收向眉心的折线灯标出正面。胸口开口菱形与锁骨共用这条斜线。肩甲、腕箍、护膝的紫色横向分布在身体活动区域，白色沿头冠、胸甲、前臂和胫骨形成四处明暗对照。机身中线保留深色。侧翼是视觉件，电机、头部和光学部件均沿用躯干的运动约束。

|部位|近似 sRGB|材质与处理|
|---|---|---|
|肩甲和护膝|#6D26C7|深紫金属底层与透明涂层|
|侧翼、局部切面|#8530E9|亮紫色，强调边缘转折|
|头冠、胸甲、前臂、胫甲|#EBEDF5|偏冷白的陶瓷面层|
|关节、腰腹|#262630 与 #12141D|分开金属反光与哑光软连接|
|折线眼灯|#B053FF|发光材质输入色，合成辉光与照明会改变成片观感|

## 视觉规则

- 正面首先应当看见眼灯和胸标。背面的编号与两道竖灯帮助判断朝向。轮廓光留在侧翼、肩部和手臂边沿。
- 舱体使用低饱和紫灰结构和偏冷的工作灯。保持地球蓝色，避免全景和机身混成一片。
- A 霜弧保留为白色弧形面罩备选，C 蚀月保留为环形单眼备选。三案为同一台 ODY-01 的设计对比。
- 可选的后续灯光设计让眼灯传达注意方向，用胸标脉冲表示试探与确认。只能映射机器人已经获得的判断。当前灯光为静态，尚未接入策略输出。

## 文件与镜头

|文件|说明|
|---|---|
|[ODY01_VESPER.blend](ODY01_VESPER.blend)|夜隼与 ASTERIA 完整场景，10 台相机，默认 08 号机位，帧 94|
|[Three_Studies.blend](Three_Studies.blend)|三种可编辑造型同场，01 号半身，02 号全身，帧 49|
|[Trio.png](Trio.png) · [Lineup.png](Lineup.png)|三款造型从左至右分别为 A、B、C|
|[VESPER_Ortho.png](VESPER_Ortho.png)|正面、右侧、背面正交参考图，使用 1 帧站姿，不作工程尺寸依据|
|[VESPER_Cover.png](VESPER_Cover.png) · [VESPER_Face.png](VESPER_Face.png)|08 号机帧 94 和 07 号机帧 49|
|[VESPER_Tower.png](VESPER_Tower.png) · [VESPER_Bay.png](VESPER_Bay.png)|09 号机帧 48 和 01 号机帧 150|
|[姿态复核](ODY01_VESPER_check.json)|251 帧 × 30 个运动刚体的世界坐标与四元数核对|

Blender 4.5.18 LTS。按空格播放，F12 渲染，场景属性中可选摄影机。实体视口方便编辑，金属、黑玻璃和眼灯的最终观感以 Cycles 为准。没有 OptiX 时可切换为 CPU 与 OpenImageDenoise。机身和舱体分组保留，命名以 V02 开头的材质属于本次设计。

**视觉版本边界**　沿用已有 MuJoCo 标准动作轨迹，未启动训练。装甲、头翼和背包未计入仿真质量、惯量或碰撞。三视图与环视用于外观评审。转台使用固定姿势，每格 5°，不能据此推断机器人能原地转身。舱内与 4K 图展示的也是空手动作。

## 复现

生成脚本 [build.py](build.py) 复用项目父目录下的 blender、p1 和 assets 子目录。可移植压缩包保留这些依赖。已有文件直接打开即可。如要重新生成，请先另存手动改动，命令会覆盖同名输出。在项目父目录的 PowerShell 中执行下列命令。

```powershell
$bl = 'D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe'
& $bl -b --factory-startup --python-exit-code 1 -P ODY01_Violet\build.py -- bay B save final Cover Face Tower Bay
& $bl -b --factory-startup --python-exit-code 1 -P ODY01_Violet\build.py -- compare save
& $bl -b --factory-startup --python-exit-code 1 -P ODY01_Violet\build.py -- sheet B
& $bl -b --factory-startup --python-exit-code 1 -P ODY01_Violet\build.py -- spin B
& $bl -b --factory-startup --python-exit-code 1 ODY01_Violet\ODY01_VESPER.blend -P ODY01_Violet\verify.py
```

G1 基础机械件和坐标来自 [Google DeepMind MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_g1)，版权归 Unitree Robotics，保留[原始 BSD 三条款许可](../assets/unitree_g1/LICENSE)。地球表面图来自 [NASA GSFC / SVS Blue Marble](https://science.nasa.gov/svs/blue-marble-a-seamless-image-mosaic-of-the-earth-wms/)，制作人员包括 Reto Stöckli 与 Robert Simmon。大气与云层为场景效果。
