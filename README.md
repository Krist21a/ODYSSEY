<p align="center">
  <img src="media/showcase/odyssey.svg" width="100%" alt="ODYSSEY · Humanoid Robotics · ASTERIA / Unitree G1"><br>
  <a href="ASTERIA/media/Solitude.png"><img src="ASTERIA/media/Solitude.png" width="100%" alt="倒悬之城 · 末班车。G1 独自站在断桥前，地球从悬挂的城市下方升起。"></a>
</p>

<p align="center"><strong>人类消失后的第十二年，末班车还停在断桥前。</strong><br>
一台 G1 要怎样穿过这座城，判断脚下能否站稳、手里的货物能否接住？</p>

## 最新实验　｜　P2.1.5 · G1 与 Inspire DFQ

[![同一供电箱前，P2.1.4 自建手与 P2.1.5 因时 DFQ 对照](training/p215/video/DFQ_AB_546.jpg)](training/p215/video/DFQ_AB.mp4)

**能不能夹住拨板，跟着转过机械挡点，再松开？** 在标定工位上，G1 从站姿走近，推开柜门，五指同时承载 438 毫秒。拇指和中指连续对夹 616 毫秒，过挡后保持了 202 毫秒。夹持期间拨杆转了 24.42°，腕俯仰关节转了 24.25°。手离开后没有回碰。

[Blender 原速对比](training/p215/video/DFQ_AB.mp4) · [MuJoCo 同机位对比](training/p215/video/Contact215.mp4) · [50 fps 微距与五指受力](training/p215/video/Macro215.mp4) · [独立核查](training/p215/checks/README.md) · [模型、轨迹和复跑说明](training/p215/README.md)

**工位偏差仍会影响施力。** 在同一起步状态、32 种柜位及阻力扰动下，32 次都夹持过挡、复电、撤手并稳站，8 次同时满足载荷和碰撞限制。小扰动组通过 7/16，大扰动组通过 1/16。[逐例记录](training/p215/clean/sensitivity.json)

新手来自[宇树发布的 G1 配套 Inspire DFQ](https://github.com/unitreerobotics/unitree_ros/blob/247d4bb35c692b82bd83e39a9ef710d6747c9c53/robots/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf)，有 6 个独立驱动、12 个运动关节。[原始文件及许可](training/p215/DFQ)随项目提供。对照为 [P2.1.4 自建手](training/p214/README.md)。两版的接近动作和控制器也有差异。全部证据来自本机 MuJoCo 仿真，尚未验证实机。

### 从步态训练到供电箱作业

| 阶段 | 研究问题 |
| --- | --- |
| [P1.7](training/p17) → [P1.13](training/p113) | 受推恢复、步态模仿和全身控制 |
| [P1.14](training/p114) → [P2.0](training/p20) | 将连续仿真接入场景，完成开门、拨杆与复电 |
| [P2.0.3](training/p203) → [P2.0.8](training/p208) | 步幅、换重、制动和独立运动学习 |
| [P2.1.0](training/p210) → [P2.1.3](training/p213) | 阻力辨识、接触保护和步态切换 |
| [P2.1.4](training/p214) → [P2.1.5](training/p215) | 分指控制、联动关节和持续过挡 |

仓库包含 P2.1.4 与 P2.1.5 的完整交付清单及文件。此前阶段保留代码、实验说明、主要统计和部分权重。历史报告中的部分批量轨迹、动捕原始数据、影片和缓存仅在本地归档中。

<details>
<summary>复核 P2.1.5 标定回合</summary>

使用 Python 3.12.3、NumPy 2.2.6、MuJoCo 3.3.7。在项目根目录执行下列命令。验证程序会重算步态和整段控制序列，按原始安装文件与记录逐项检查。不同平台的浮点结果可能有差异。

~~~bash
python -m pip install numpy==2.2.6 mujoco==3.3.7
python -B training/p215/verify215.py
~~~

</details>

## 早期实验　｜　P1.6

<p align="center">
  <a href="training/p16/run/eval/G1_P16.mp4"><b>31 秒对比短片</b></a>　·　
  <a href="training/p16/README.md">实验报告</a>　·　
  <a href="training/p16/run/eval/episodes.csv">逐回合数据</a>　·　
  <a href="ASTERIA/README.md">场景画廊</a>　·　
  <a href="training/PLAN.md">研究路线</a>
</p>

**ODYSSEY 研究人形机器人如何通过动作理解物理环境。** 被推时，机器人能迈出一步改变支撑范围。接货前，它也可以轻抬货箱，判断重量。我们想知道，这些动作在什么条件下能让机器人更安全地完成任务。

封面是 Blender 里的 ASTERIA 倒悬之城。下面的动作来自原版 Unitree G1 在 MuJoCo 平地上的仿真记录。运动控制与载荷辨识目前分开验证，尚未在遗迹中自主导航或部署到实机。

## 01　受推后，什么时候该迈步？

**同一套反馈控制器，允许迈步后，确认恢复从 38/64 提高到 59/64。** 下图挑出一次向后冲量为 14 N·s 的试验。看右栏的脚跟，G1 先把左脚向后移了 21.2 cm，右脚再跟进 17.2 cm。

![三种控制器承受相同后向推力。左侧站立 PPO 和中间关闭迈步的控制器跌倒，右侧 G1 通过两步恢复平衡。](media/showcase/recovery.gif)

**回合 956006**　推力结束后 1.14 秒确认恢复。关键段半速播放，提前终止的对照保持在末帧。

| 64 组配对随机推力 | 确认恢复 | 恢复率 |
|:--|--:|--:|
| 固定站姿 | 19 / 64 | 29.7% |
| P1.5 站立 PPO | 20 / 64 | 31.3% |
| 新反馈，关闭迈步 | 38 / 64 | 59.4% |
| 手工双步控制 | 55 / 64 | 85.9% |
| 学习单步策略 | 59 / 64 | 92.2% |
| 自适应双步 | **59 / 64** | **92.2%** |

只切换迈步开关，恢复率差为 **+32.8 个百分点**，配对自助法 95% 区间为 +20.3 至 +45.3 个百分点。与手工双步相比，区间跨过零，现有样本还不能确认学习策略更好。

<details>
<summary><b>怎样算恢复？失败的五次发生了什么？</b></summary>

每次受推持续 0.10 秒，冲量为 4–15 N·s。G1 需要在 4 秒回合中保持不倒，并在推力结束后连续 0.20 秒满足双足接地、骨盆倾角不超过 5°、角速度不超过 0.5 rad/s。进一步要求回合结束时仍停稳，双步策略达标 57/64。

五次跌倒都发生在约 13–15 N·s 的强扰动下。打开[完整视频](training/p16/run/eval/G1_P16.mp4)跳到 **00:26.64**，可以看到反例。回合 954002 中，双步控制器在 2.84 秒跌倒，另两组对照恢复了平衡。

[评测条件](training/p16/run/eval/cases.json) · [逐回合结果](training/p16/run/eval/episodes.csv) · [控制器实现](training/p16/balance.py)

</details>

## 02　向前走，再稳稳停下

![相同直行和制动指令下，训练前、手工步态和训练后策略的同步回放。](media/showcase/walk.gif)

**回合 958010**　先站立 0.5 秒，再以 0.22 m/s 为目标直行，4.90 秒时发出停车指令。左栏在 2.86 秒跌倒。中、右两栏都能走完，拖尾显示足部位置。训练策略在 8 个直行初姿下平均前进 **0.925 m**，含停车余程。

## 03　原地转身，脚下漂了多远？

![相同左转指令下，基础步态、手工步态和增加转向修正后的同步回放。](media/showcase/turn.gif)

**回合 958020**　目标转角 88.2°。看脚下网格和双脚落点，能分辨身体转向与脚底滑转。下表是每项 8 个新初姿的均值。

| 指令 | 实际转角 | 原地漂移或弧线侧偏 | 达标 |
|:--|--:|--:|--:|
| 原地左转 | +90.2° | 4.1 cm | 8/8 |
| 原地右转 | −89.4° | 2.0 cm | 8/8 |
| 左弧线 | +89.7° | 0.9 cm | 8/8 |
| 右弧线 | −88.1° | 0.4 cm | 8/8 |

包括慢走和直行在内，训练策略与手工步态均通过 **48/48** 次短程测试。原地转向仍有足滑。行走中受推、长距离连续行走和复杂地面尚待验证。

## 04　下一站，倒悬之城

[![悬城。G1 从废弃观景台仰望云层里的倒悬街区。](ASTERIA/media/Gravity.png)](ASTERIA/README.md)

**第一个任务是走到吊挂的货箱前，决定能否接货。** 在 4 m/s² 的低重力台架上，2 kg 和 5 kg 的货箱受到不同吊索张力，静止时都只需 6 N 支撑力。让夹具以 0.4 m/s² 向上加速，支撑力变成 6.8 N 和 8.0 N。如果吊索同步补偿加速度，这条线索又会消失。[查看一维试探与负对照](training/probe/README.md)

这项实验用了附加的模拟腕力信号。下一步要检验 G1 能否利用试探历史做出更安全的决定。

| 阶段 | 要回答的问题 | 检验方法 |
|:--|:--|:--|
| 连续运动 | 走路时被推，能否站稳并回到原路线？ | 从空地进入遗迹首区，记录完成率、方向误差、跌倒和足滑 |
| 全身交接 | 直接接住、使用托架，还是拒绝接货？ | 先检验已知质量能否改善决策，再从同一交接状态对比保留与屏蔽试探历史 |
| 主动物理认知 | 值得再试探一次吗？ | 比较固定次数与自主选择，记录耗时、失托和安全完成率 |
| 旋转环境与多机 | 旋转舱和同伴延迟如何影响搬运？ | 分开改变重力、旋转和通信延迟，测量漂移与同步误差 |

交接实验的预设目标为安全完成率提高至少 5 个百分点，配对 95% 区间下界大于 0，事故率差的单侧 95% 上界不超过 +2 个百分点。[实验规范](p0/protocol.csv) · [开发计划](training/PLAN.md)

## 复现与数据

P1.6 使用 **CMA-ES** 优化低维反馈控制参数，六个阶段共 171 代、1,328,660 个训练控制步。仿真频率 500 Hz，控制频率 50 Hz。[轨迹复核](training/p16/run/eval/audit.json)覆盖 1,360 个评测回合、273,224 个控制步。回放来自保存的关节与基座状态。

```bash
git clone https://github.com/Krist21a/ODYSSEY.git
cd ODYSSEY
```

- **看动作**　用浏览器打开 `training/p16/run/eval/replay.html`。12 组案例支持旋转视角、变速和逐帧查看。也可用 Blender 4.5 打开 [三维回放](training/p16/run/eval/G1_P16.blend)。
- **复核实验**　按 [P1.6 实验说明](training/p16/README.md) 配置 Python 3.12、NumPy 和 MuJoCo 3.3.7。查看[策略参数与记录](training/p16/run)、[统计结果](training/p16/run/eval/report.json)或 [P1.5 站立基线](training/README.md)。
- **逛场景**　用浏览器打开 `ASTERIA/TwelveYears.html` 切换镜头，或打开 `ASTERIA/index.html` 查看交互地图。[观景台 Blender 工程](ASTERIA/blender/Solitude.blend) · [早期 ODY-01 原型](PROTOTYPE.md)

[研究设计](p0/plan.md) · [v0.1.5 站立基线](https://github.com/Krist21a/ODYSSEY/tree/v0.1.5) · [v0.1.6 运动实验](https://github.com/Krist21a/ODYSSEY/tree/v0.1.6)

---

原版 G1 模型来自 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_g1)，版权归 Unitree Robotics，见[模型许可](ASTERIA/assets/unitree_g1/LICENSE)。地球纹理来自 [NASA Blue Marble](assets/earth_source.txt)。[素材与署名](PROTOTYPE.md)
