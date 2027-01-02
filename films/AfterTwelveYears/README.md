# ASTERIA · AFTER TWELVE YEARS
## 十二年后

候车区的灯亮了。围巾还搭在椅背上。

先看 [电影](AfterTwelveYears.mp4)，再看 [十二张分镜](storyboard.jpg) 或打开 [Blender 工程](AfterTwelveYears.blend)。主片长 29.60 秒，共 740 帧，25 fps，1920 × 1080，2.39∶1 有效画面 1920 × 804，H.264 High / BT.709 / yuv420p，48 kHz 双声道 AAC。原声只有环境和机械拟音。片名、字幕、扫线、光学效果与声音在后期脚本中合成。Blender 工程提供无字的连续电影层，含相机、机械动画和灯光，可直接修改，地球纹理已打包。Blender 第 1 帧对应影片第 0 帧。

### 镜头与因果关系

| 片中时间（秒） | 帧号，含两端 | 画面 |
|---|---|---|
| 0–3.20 | 0–79 | 低机位沿湿金属地坪移动。脚步来自支撑载荷越过 8 N，且此前卸载超过 76 ms |
| 3.20–7.60 | 80–189 | 断裂环形枢纽和倒悬交通塔显露，空座仍在暗处 |
| 7.60–12.40 | 190–309 | 跟随 G1 接近柜前，减速停车 |
| 12.40–16.60 | 310–414 | 稳定换重、交接、右掌推开内摆门 |
| 16.60–21.80 | 415–544 | 同机位切入原始仿真，压下拨杆，灯亮时扫回 |
| 21.80–25.20 | 545–629 | 撤手立定，检修灯逐段恢复 |
| 25.20–29.60 | 630–739 | 拉远，留下座椅、行李和那条橙色围巾 |

电影场景从 ASTERIA/blender/Solitude.blend 重搭，新增断环、倒挂结构、站台和能源柜。view、look、dark 是合入真实动作前的站位测试，允许静态代理。keys 是动作合入后的试渲帧。still_*.jpg、title.png 与 cover.png 来自成片编码前，storyboard.jpg 从交付 MP4 反解。影片无真人替身，没有重复走路周期、姿态插帧、拖动根节点或改速。

### 单次连续仿真

- 这是经过选样及柜位标定的普通柜成功案例。种子 2188005，9.81 m/s²，原版 G1 自由基座和 29 路执行器，2 ms 积分，20 ms 控制。步行速度指令 0.405 m/s。用已训练的 P2.0.8 Balance 和制动模式 7 接近 5.15 m 目标。工作位相对这个目标预先平移 −49 mm、−22 mm。机器人与柜体在任务开始后都持续积分。
- 初筛 36 次未获满足力预算的完整成功。再扫 80 组接近与柜位组合，其中 3 组满足拍摄筛选条件。选择 Balance_2188005_5.15_49_-22。两批参数并非独立同分布，不能推导成功率。见 attempts.json 和 dock.json。操作输入来自本体历史和已有动作参考，使用已知设备布局。本片不验证视觉自主定位或实机能力。
- P2.0.8 输出的 804 个步行控制量重放至 P2.1.3 接口，交接发生在仿真 16.08 秒、片中 14.20 秒。交接时距标定目标 5.32 cm。verify_actor.py 在最终机柜世界中在线重算全部 804 周期，指令、位置、速度最大差均为 0。P2.1.3 调用 P2.1.1 的操作模板并适配交接姿态，依本体观测及三个 choose 网络决定继续按压。用原装固定形状的手掌，无独立抓握。P2.0.8 没有单独学习开柜。
- 影片从仿真 1.880 s 开始，每帧对应第 940 + 20 × 帧号 个物理步。末帧采样于 31.440 s。原回合在 26.580 s 完成并已撤手站稳，随后继续在重力下维持末次执行器目标，积分到 31.478 s。最后 4.90 秒对应这个保持段。无运动拼接，没有第二段巡航。
- 片中 15.814 s 触门，16.368 s 开门，19.958 s 实际触杆，20.946 s 到定位区，21.086 s 通过互锁。门峰力 6.92 N，杆峰力 4.06 N，杆冲量 0.226 N·s。互锁时杆角 0.5451 rad。P2.1.3 分类决定在片中 19.60 s，早于此次真实触杆，因此这一案例不能证明已凭接触识别阻力。复电与操作结果由物理监视器认定。
- 第 528 帧是复电后的第一个视频采样，指示灯亮起。第一组和末组地面引导灯于第 542、578 帧开始亮。光传播、漏光、水纹和回声为艺术表现，未计算电网或水体力学。真实地面为刚性平面。接触检测仅涉及右腕所属手部与设备。求解器软接触最大深度约 5.71 mm，足底碰撞球约 5.47 mm。可见足底顶点最低约 −4.02 mm，右手网格顶点相对门和杆的未倒角包围实体最大进入约 0.126 和 0.068 mm。clearance.json 是逐帧顶点抽检结果，无法排除采样间或三角面间的交叠。

### 扫线和声音

第 420 帧至 437 帧，2 像素白线由右向左，左电影、右仿真。第 437 至 515 帧是完整 MuJoCo 画面。第 515 至 532 帧由左向右返回。两次各 0.68 秒，完整仿真保持约 3.12 秒。113 张原画存于 raw，机位与投影存于 registration、camera.json 和 plan.json。两侧共用同一时刻的刚体变换和视场。原画使用 MuJoCo 渲染器和原机柜几何，设置头灯、地面颜色与指示色，后期只加小型来源标识和扫线。原点重投影最大偏差小于 0.006 px。35 个 G1 网格的可见顶点抽样投影差小于 0.002 px。材质、倒角和灯光会改变像素外观。

AfterTwelveYears.wav 为自制 48 kHz 立体声，26 次实测落脚，柜门铰链、拨杆、继电器和站台电流声按事件排布。最后 1 秒静音。sound.json 保存事件与采样点。master.json 记录逐帧解码、码流、音频峰值及编码前后缩略图误差。checks.json 记录成片扫线位置、分段声画相关、亮度和极值。blend_check.json 来自另外一个路径的同哈希副本 Transit.blend，内含 740 帧回读误差与缺失文件清单。SHA256.json 列出交付文件校验值。

### 本次交付检查

| 项目 | 实测 |
|---|---|
| 完整解码 | 740 帧，未发现相邻重复缩略图。末两帧随片尾淡出进入黑位 |
| 扫线 | MP4 中 32 帧可见白线均在预计边界一像素以内 |
| 声音 | 解码峰值 −1.889 dBFS。落脚、接近、触门、触杆、复电、收尾等六处相对母带的采样偏移均为零 |
| 工程回读 | 无缺失贴图。用 render_baked.py 独立重渲 130、430、597、711 帧，平均绝对差均低于 0.018 个 8 位色阶 |
| 资源 | 662 张 Blender 主片底图，单张渲染中位耗时 1.37 s，累计约 895 s。显卡总占用采样最高 4143 MiB。见 render_check.json |

### 复现和修改

建议复制影片目录后操作，以保留原始版本。使用 Windows、Blender 4.5.18 LTS、Cycles OptiX 5 samples + 降噪、Python 3.12.3、NumPy 2.2.6、Pillow 11.3.0、imageio-ffmpeg 0.6.0、MuJoCo 3.3.7。后期沿用 Windows 的 Century Gothic、Segoe UI 和微软雅黑 Light。下面在影片目录运行，把解释器路径改成对应本机安装位置。只重渲画面和合成时，随片的原画、原声、轨迹与 .blend 已够用。GPU 或降噪器改变时可能有少量像素差异。

~~~powershell
$python = '..\..\..\26_ECHO\.sim\Scripts\python.exe'
$blender = 'D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $python -B cut.py --check
& $python -B verify_movie.py
& $blender -b --factory-startup --python-exit-code 1 -P render_baked.py -- 130 430 597 711
& $blender -b --factory-startup --python-exit-code 1 -P render_baked.py
& $python -B cut.py --frames rerender
& $python -B verify_movie.py
~~~

render_baked.py 跳过已完成的帧，临时文件写完才改名。若修改了画面，请改用新的缓存文件夹或单独移走要更新的帧。第 437–514 帧由原画覆盖。若改动扫线段相机，请先在 layout.py 同步机位并按下方流程重新生成两套画面。

需要重新跑控制或从资产重建时，在保留 ASTERIA 与 training 的 27_ODYSSEY 项目结构中进行。actor.json 记录源模型、场景、控制器与导入依赖的 SHA-256。rerun.py 将重算输出写到 repeat，再与 take.npz 比对。join.py 和 dock.py 用于完整复跑筛选，可跳过。record.py 读取 take.npz 再积分并导出 rig.npz。完整渲染缓存约数 GB，可断点续渲。

~~~powershell
& $python -B verify_actor.py
& $python -B rerun.py
& $python -B layout.py
& $python -B record.py
& $blender -b --factory-startup --python-exit-code 1 -P stage.py -- bake 1920 5 registration
& $blender -b --factory-startup --python-exit-code 1 -P validate_blend.py -- AfterTwelveYears.blend
& $blender -b --factory-startup --python-exit-code 1 -P clearance.py
& $python -B original.py
& $python -B foley.py
& $python -B foley.py --check
& $blender -b --factory-startup --python-exit-code 1 -P stage.py -- final 1920 5 renders all
& $python -B cut.py
& $python -B cut.py --check
& $python -B verify_movie.py
~~~
