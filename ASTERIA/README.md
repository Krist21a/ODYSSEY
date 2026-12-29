# ASTERIA ｜ 三环之城

**第二版 · 第十二年 · 2087 年**

打开 [第十二年](TwelveYears.html) 直接从新版观景台开始。按左右方向键或点选标题换镜头，单击大图查看原始分辨率。打开 [交互地图](index.html) 默认显示首区平面。

| 镜头 | 画面 | 文件 |
| --- | --- | --- |
| 末班车 | 地球、断桥和空旷的街区。三节车厢仍停在缺口前 | [3600 × 1600](media/Solitude.png) |
| 空座 | 长椅上的围巾还没被人拿走，窗前只剩一台 G1 | [3072 × 1536](media/Scarf.png) |
| 悬城 | 从低处仰望悬挂街区、塔楼和失修的温室穹顶 | [3072 × 1536](media/Gravity.png) |
| 苏醒大厅 | 电缆垂下，窗灯熄灭，潮气和浮尘包围着仍在供电的舱位 | [2880 × 1440](media/Receiver.png) |

前三个镜头来自同一个 [观景台工程](blender/Solitude.blend)，G1 站在同一个位置。选择编号 01、02、03 的相机，按小键盘 Ctrl + 0 设为活动相机。相机 01 使用 3600 × 1600，另外两台使用 3072 × 1536。[苏醒大厅](blender/Receiver.blend) 是另一份场景。两份工程均可直接打开。镜头使用静态摆位，没有训练或生成 G1 行走轨迹。

[气氛设定图](media/TwelveYears_Study.png) 使用图像模型生成，用来确定断桥、空座与围巾的构图。城市、列车、观景台、植被、披巾与地面均由三维几何构成，渲染时未使用这张图作为贴片或背景。远处的地球为球体和 NASA 纹理。玻璃前方是室内交通峡谷，雾层、湿地面与尘埃是表现设定，未求解空气和水的流动。

第二版将首区 04 观景台单独搭建为镜头场景，镜头原点附近采用局部坐标。建筑、倒挂设施、桥和列车按画面需要安排，未与总图上的每栋建筑逐一配准。苏醒大厅沿用首区的真实局部摆位和网格。新增碎片、藤蔓、线缆、座椅等只用于视觉展示，未改动首区的路线和碰撞模型。

初版的 [观景台](blender/Overlook.blend)、[观景台渲染图](media/Overlook.png) 和 [苏醒大厅渲染图](media/Wake.png) 仍保留。图册中的“初版对照”可直接切换回原镜头。

打开 `index.html` 即可离线看图。点击八个空间的名字可以读现场记录。用右侧的开关或图上的南闸切换供电状态。全站与剖视图的底栏可以隐藏标注、打开原图。

## 如何读这张地图

2075 年，人类与这座地球轨道站失去联系。十二年后，维护大厅的一台 Unitree G1 收到了来自地球的新指令。设计可容纳十二万人，现存人类为零。路灯、报站系统和部分货运设备依然按旧时刻表运转。

1. **全站总图**。中央轴沿 X 轴延伸约 8 km，三座旋转环共用 1,500 m 参考半径，参考层直径 3 km。外壳、防护梁和天线在参考层以外。此处采用 ASTERIA 的三环设定，旧版 ODYSSEY 的小半径实验仍保存在原目录，参数各自独立。
2. **首区平面**。居住环内壁的一段，跨度 158 × 129 m。八个空间和十一段通道的地板投影合计 9,094 m²，含固定设备占地，未扣墙厚。原点为中央大厅，+X 通向交通站，+Y 沿环向指向观察廊，+Z 指向环轴。方向在本图内定义。
3. **空间剖视**。固定展示初始断电状态。平面图切换南闸只改变路径计算与平面图标识。剖视里有桥吊、维护舱、空车、备件架和机械臂。每个房间有独立集合，南闸单独命名为 BULKHEAD。
4. **苏醒现场**。西端维护厅十二个舱位，起点为 (−60, 0) m，G1 面向 +X。使用 Menagerie 原版网格和 stand 关节姿态。
5. **倒悬之城**。在观景台 (0, 58) m 手工放置同一台 G1，面朝 +Y。另建一段按 1,500 m 半径弯起的街区，表现城市、轮辐和下一座环之间的纵深。此图与苏醒现场都是静帧，未产生行走轨迹。

## 路线与空间叙事

| 路线 | 走法 | 中心线里程 |
| --- | --- | --- |
| 线索调查 | 苏醒大厅 → 中央大厅 → 全景观察廊 → 倒悬城观景台 → 东侧转角 → 无人交通站 → 维修车间 → 无人货运港 | 341 m |
| 工具仓西线 | 苏醒大厅 → 工具仓库 → 无人货运港 | 105 m |
| 南闸断电 | 中央大厅 → 无人交通站 → 维修车间 → 无人货运港，或从西侧绕行 | 165 m |
| 南闸复电 | 中央大厅 → 无人货运港 | 45 m |

调查路线在时间线上刻意绕远。先到观景台看见对面的住宅亮灯，再从无人站台追踪供电线路，在车间发现旁路，最后在货运港找到当天发出的货单。西线可以直接抵达货运港，会错过这些线索。闸门位于 (0, −22.5) m。当前由读图者手动切换，后续可把维修设为触发条件。

**比较南闸效果时请以中央大厅为起点。** 从苏醒大厅出发，不论闸门是否通电，总有一条 105 m 路线。复电后的差别是多了同样长的选择。交互图按 Dijkstra 算法计算，若等长只显示一条。里程指图上约定的通道中心线长度，实际控制还需要考虑转身、观察、避障和定位误差。

## 哪些内容可以进入仿真

- `maps/deck.json` 是 `layout.py` 导出的几何与拓扑基准。平面图、首区剖视和 MuJoCo 都读取其对应数据。环城远景、NASA 地球、交通和叙事中的设施状态用于表现世界观。
- `simulation/closed.xml` 与 `simulation/open.xml` 各包含一台 G1，身体参数、关节、执行器与站姿沿用原模型。两版采用同一连续碰撞地板、静态边墙及设备代理盒，区别为有无南闸。XML 相对引用 `assets/unitree_g1/assets`，移动时保留目录结构。
- 碰撞场景采用局部切平面，重力在 −Z 方向固定为 4 m/s²，方便比较地图变动。这是本稿的设计取值。未加入真实旋转参考系、曲率、科里奥利力、气压或舱外失重过渡。静态碰撞墙高 2.2 m。灯带、顶棚、悬吊箱、吊轨与装饰件没有逐面碰撞。
- `maps/checks.json` 记录本机实测。用 MuJoCo 3.3.7 的 stand 关键帧和原位置目标，各步进 1,000 次即 2 s。按约 0.1 m 间隔采样图上中心线到静态碰撞盒的二维净距，筛查阈值 0.55 m。断电版仅南闸直连段受阻，复电版十一段均通过。除已关闭的南闸外，最小抽样净距为 2.05 m。检查范围不包括动态穿越、全身扫掠或可靠性验证。没有训练、硬件控制或跑分。

## 本地文件与复现

| 入口 | 内容 |
| --- | --- |
| `index.html` | 离线交互图册，起点终点可选，使用同级 media 与 maps 目录 |
| `maps/Station.png`、`maps/Deck.png`、`maps/Iso.png` | 带标注的全站、平面、剖视图 |
| `maps/Wake.png`、`maps/Overlook.png` | 初版现场图，第二版截图文件名加 _02 |
| `maps/Deck.svg` | 默认调查线的静态矢量版 |
| `media` | 初版与第二版 Blender 无标注图、单列的气氛设定图 |
| `blender/Station.blend` | 全站外观，按环划分，地球纹理已打包 |
| `blender/Sector.blend` | 首区剖视与苏醒大厅共用模型，默认剖视相机 |
| `blender/Overlook.blend` | 独立观景台和环城远景，地球纹理已打包 |
| `simulation` | 南闸开与关的两份 MuJoCo 场景，局部平面简化碰撞 |

场景设计采用三种细节层次。全站只表达环、辐条、中央轴与各设施的体量。苏醒区是独立的米制局部场景。观景台复用室内地板与原版 G1，窗框高度与远景按镜头单独细化。它们不构成一座无缝开放世界。地球仅用作构图参照，未进行轨道测算。G1 在 Blender 中由 35 个静态视觉网格组成，运动学和动力学模型在 MuJoCo 里。

本机检查用到了 Blender 4.5.18 LTS、Cycles、Python 3.12、NumPy 2.2.6、MuJoCo 3.3.7 与 Node.js 24。浏览本图册无需启动服务器或安装依赖。

以下离线重建命令从 `ASTERIA` 目录运行，会覆盖同名生成文件。Blender 路径与 Python 环境对应原电脑上的安装。先执行 physics.py 导出几何和姿态，再依次构建场景。若只需要读图，直接打开现有成品。

```powershell
$Blender = 'D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe'
$Python = '..\..\26_ECHO\.sim\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
& $Python -B physics.py
& $Blender -b --factory-startup -t 6 --python-exit-code 1 -P scene.py -- station
& $Blender -b --factory-startup -t 6 --python-exit-code 1 -P scene.py -- sector
& $Blender -b --factory-startup -t 6 --python-exit-code 1 -P scene.py -- overlook
& $Blender -b --factory-startup -t 6 --python-exit-code 1 -P solitude.py -- multi
& $Blender -b --factory-startup -t 6 --python-exit-code 1 -P receiver.py
& $Blender -b --factory-startup -t 4 --python-exit-code 1 -P source\check_blends.py
node publish.js
```

在 Blender 命令末尾加入 `draft` 可把试渲染写到 work 目录。观景台加载现成的 Sector.blend，重建或更改首区模型后需要重新构建它。初版苏醒镜头由 sector 脚本在保存剖视版本前渲染。手动重现时切到相机 02，打开集合 11 的视口和渲染，关闭两盏 Open top 日光，改为 2560 × 1440，曝光设为 −0.56。脚本 publish.js 会更新 HTML 和 SVG 及运行路径测试。maps 下的 PNG 是本次图册的存档截图。

## 素材出处

- Unitree G1 模型来自 Google DeepMind 的 MuJoCo Menagerie，固定在提交 `0b8773ab17a2472e819ac366cd9f73d4df352435`。授权与版权声明保留在 [模型许可](assets/unitree_g1/LICENSE)，各文件校验值在 [来源清单](assets/sources.json)。
- 地球表面采用 NASA Goddard Scientific Visualization Studio 的 [Blue Marble 原始底图](https://assets.science.nasa.gov/content/dam/science/cds/svs/a000000/a002900/a002915/bluemarble-2048.png)。原始文件位置也保存在 assets/earth_source.txt。云、星空和大气边缘由着色器与程序几何生成。
- 环城、空间站、首区、渲染机位、地图与故事线为本项目设计。图中设施状态均属虚构。
