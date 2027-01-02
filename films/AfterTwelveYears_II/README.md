# ASTERIA · 十二年后 / 供电箱精修版

建议先看 [12.8 秒操作特写](Switchgear.mp4)，再看 [29.60 秒完整电影](AfterTwelveYears.mp4) 和 [原版与精修版 1× 动作对照](Contact_AB.mp4)。[Blender 工程](AfterTwelveYears.blend) 包含可编辑的模型、材质、相机、逐帧运动和灯光。电影的扫线、片名、调色与声音由后期脚本生成。各片独立解码验证，校验值见 SHA256.json。

## 手能做哪些动作

原项目的 ASTERIA/assets/unitree_g1/g1.xml 使用 29 路执行器。腕关节具备滚转、俯仰和偏航。右手的 right_rubber_hand.STL 与 right_wrist_yaw_link 刚性连接，没有可驱动的指节。手掌和手指一起运动，指间距离固定。本片依靠掌缘贴靠、腕部转动、肘部推送和躯干换重。没有独立屈指、捏握或虚构手指动作。

hand.json 来自实际 XML 与实录。片中 15.80–16.93 s 推门时腕俯仰的最大最小值之差为 51.35°，19.36–20.75 s 拨杆时为 5.74°。手掌相对腕末端的姿态在全部 740 帧保持不变。若改用多指手，需要建立新的质量惯量、碰撞、关节和执行器，再重新验证接近、接触与撤手。

## 同一工位的动作修订

沿用上一版仿真种子 2188005、9.81 m/s²、普通柜、已标定位置、2 ms 物理积分、20 ms 控制。reference213.npz 是第一版 take.npz 的原样副本。actor.json 对应第一版步行来源与依赖。P2.0.8 Balance 的前 804 个步行控制周期未动，仿真 16.08 s 交接。之后取 P2.1.3 已成功回合的控制量作离线参考，增加连续过渡、指令滤波、踝部平衡反馈、掌位小幅修正和分阶段减速。全程通过执行器重新积分，没有改写根节点、补关键帧或驱动道具。

接触辅助使用 MuJoCo 模拟掌力和真杆角。掌力超过 0.45 N 后短暂降速，在越过 0.27 rad 附近再缓行。它依赖仿真量和已知参考。未训练新网络，也没有证明纯本体阻力辨识或实机可行性。sweep.json 和 refine.json 共 34 个同工位参数组合，23 个通过筛选。profile.json 固定了最终组合。这里的计数不能解释为独立成功率。

| 同一回合交接后的测量 | 原版 | 精修版 |
|---|---:|---:|
| 最大单关节指令变化，rad / 20 ms | 1.151 | 0.0617 |
| 右腕原点峰速，m/s | 2.959 | 0.532 |
| 右臂 7 关节速度向量的峰值，rad/s | 22.38 | 3.64 |
| 右臂 7 关节加速度向量的均方根，rad/s² | 60.14 | 4.48 |
| 开门峰力，N | 6.92 | 3.58 |
| 拨杆峰力，N | 4.06 | 1.81 |
| 拨杆受力高于 0.1 N 的累计时间，s | 0.234 | 0.454 |
| 拨杆冲量，N·s | 0.226 | 0.257 |
| 片中复电时刻，s | 21.086 | 21.310 |

峰力下降，持续施力时间和总冲量增加。原版和精修版均完成复电、脱离接触、撤手稳站。对照影片为两次真实积分结果，统一相机、同起点、无变速，截取主片第 336–615 帧。显示的右腕速度按过去 20 ms 差分，接触力取过去 40 ms 内门板与拨杆的较大峰值。静音对照便于观察动作。assessment.json 包含复跑一致性、同轴对照和去掉两次接触缓行的结果。

### 锁死对照

同一条普通柜指令直接用于锁死柜时，监视器在 21.75 N 提前停止该对照，未复电。另行测试 supervision.py，按每个 2 ms 物理步检查模拟力和累计冲量，超过 3.5 N 或 0.5 N·s 后沿已发过的指令退回并平滑衔接撤手。锁死组实测峰值 11.06 N，冲量 0.199 N·s，未复电且撤手稳站。阈值是触发条件，实际峰值可越过阈值。普通柜组未触发保护，其状态逐项与主片一致。保护组另存为 refusal.npz，未混入正片。仅限该仿真工位。

## 画面与复电

柜体重做搪瓷外壳、侧向线缆与抱箍、散热百叶、铜排、陶瓷绝缘子、分段铰链、拨板防滑面、密封条、紧固件、双指针表和透光指示窗。指针的阻尼回摆、照明、电流拟音是互锁触发的艺术表现。没有求解电网或测量真实电压、电流。门与拨杆的角度来自物理模型。新增装饰不参与力学。fit.json 记录第 345–615 帧检查右手、腕与肘相对新增外观件的三角面相交，只有接触面的防滑层。clearance.json 检查手掌顶点相对未倒角压板的重叠，门板约 0.068 mm、拨板约 0.029 mm。可见足底最低约低于地面 4 mm。样本检查无法排除采样间的相交。

| 主片时间 | 动作或镜头 |
|---|---|
| 0–3.20 s | 复用上一版低机位开场 80 帧，intro.py 逐帧检查动作、相机与原图哈希 |
| 3.20–12.40 s | 城市、接近和停车，重新渲染新设备 |
| 12.40–15.08 s | 供电箱中景，14.20 s 开始控制交接 |
| 15.08–17.24 s | 掌缘特写，15.802 s 触门，16.400 s 达到开门条件 |
| 17.24–21.80 s | 下探与拨动，19.364 s 触杆，21.170 s 到位，21.310 s 通过复电互锁 |
| 21.80–23.40 s | 表针起摆、回稳，灯光向空站台延伸 |
| 23.40–29.60 s | 撤手落定、远景与片名 |

电影保留白线扫入、扫回，帧 433–450 自右向左，488–505 自左向右，左侧电影、右侧 MuJoCo。raw 目录为同一机位 73 张真实原画，配准数据见 registration、raw.json 和 blend_check.json。Switchgear.mp4 使用第 310–629 帧的纯 Blender 电影层，切去扫线音效，保持相同时间轴。主片从模拟时间 1.88 秒开始，第 i 帧取第 940 + 20 × i 个积分步。仿真 26.74 秒完成任务后，继续保持末次执行器目标并正常积分至影片结束。

## 复现

建议在副本运行，避免覆盖导出结果。Windows / Python 3.12 / MuJoCo 3.3.7 / NumPy 2.2.6 / Pillow 11.3 / imageio-ffmpeg 0.6 / Blender 4.5.18 LTS。Blender 时间线从 1 开始，对应影片帧号加 1。仅修改外观时可直接使用工程和随片音轨、原画及后期脚本。帧 307–584 为 Cycles OptiX 5 采样，其他新帧 4 采样，均使用降噪。独立渲染器会重算开头 80 帧，光照和图像可与使用第一版开场的发行版略有差异。更换机位要重新输出 MuJoCo 配准原画。缓存按帧续跑，修改后请改用新目录。

~~~powershell
$py = '..\..\..\26_ECHO\.sim\Scripts\python.exe'
$bl = 'D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $py -B cut.py --check
& $bl -b --factory-startup --python-exit-code 1 -P render_baked.py
& $py -B close.py --frames rerender
& $py -B cut.py --frames rerender
& $py -B verify_movie.py
& $py -B details.py
~~~

完整流程需要保留原工程 ASTERIA 与 training。以下从已选定的执行器参考重新计算，省去控制器参数扫描。额外运行 precision.py 不带 save 参数可重复首轮搜索，refine.py 为第二轮。intro.py 仅在有上一版原图缓存时运行，省略它会重渲开头。输出编号为从零开始的影片帧号。

~~~powershell
& $py -B precision.py save
& $py -B record.py
& $py -B hand_check.py
& $bl -b --factory-startup --python-exit-code 1 -P stage.py -- bake 1920 5 registration
& $bl -b --factory-startup --python-exit-code 1 -P validate_blend.py -- AfterTwelveYears.blend
& $bl -b --factory-startup --python-exit-code 1 -P fit_check.py
& $bl -b --factory-startup --python-exit-code 1 -P clearance.py
& $py -B original.py
& $py -B assess.py
& $py -B supervision.py
& $py -B compare.py
& $py -B foley.py
& $py -B foley.py --clean
& $bl -b --factory-startup --python-exit-code 1 -P stage.py -- final 1920 5 plates all
& $py -B close.py
& $py -B cut.py
& $py -B verify_movie.py
& $py -B details.py
~~~

附带的 render_check.json 为工作副本本轮渲染日志统计。reference.npz 存储编码前缩略图，master.json 和 checks.json 对应最终 MP4 的解码、扫线、音画同步与画幅检查。
