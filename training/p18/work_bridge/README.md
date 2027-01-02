# P1.8 动作衔接控制

[bridge.py](../bridge.py) 的 Controller() 包装 P1.7E 的 guard.Controller。控制只读当前指令、基座和关节状态，并保留自身历史。它分别平滑腿、踝、腰、臂的关节目标，用第三段低通的差值补偿相位滞后，受扰时减轻平滑，同时调整摆腿、脚尖和躯干参数。调整后的目标在每个物理控制周期开始前发出。速度预测器按实际发送的下肢和腰部目标更新。这里未使用动捕数据，单独评估过渡控制，动捕与全身动作另行集成。

上层可读取 self.base、self.phase、self.envelope、self.stress。若在 act 之后再向下肢或腰部叠加偏置，可调用 correct_observer(e, residual[:15]) 同步速度预测器。冻结参数 best.npy 与 soft1/best.npy 以及 panel/best.npy 相同，SHA256 为 753a602bdf4c7df80c03f9201f9659102fc7aa53d23c37a403a2c4899e65fa84。

## 运行记录

- [优化程序](../bridge_fit.py) 用 P1.7E 的 sim17e.rollout 进行 MuJoCo 仿真。CMA-ES 优化 20 个参数，每代 10 个候选，共享 3 个随机场景。20 代合计 **187,414 个训练控制步**，另有 43,456 个开发复核步。每个控制周期 20 ms，物理步长 2 ms。固定开发集 8 回合，第 8 代的分布中心得分最高。日志和检查点见 [progress.jsonl](soft1/progress.jsonl) 与 [state.npz](soft1/state.npz)。
- [筛选程序](../bridge_panel.py) 使用另外 40 个场景，种子 2152020–2152059，包含连续变速、弯道、一次或两次中停再起步、行进受推和刹车受推。P1.7E 与 4 个候选合计 200 回合、78,843 个控制步。排名兼顾存活、停稳、精停、位置、航向和同组停稳回合的平滑性比值。最终选中 CMA-ES 最佳参数。该面板用于选型，正式结论应使用独立留出评测。见 [场景和参数](panel/specs.json) 及 [筛选统计](panel/report.json)。

| 40 个配对场景 | P1.7E | 过渡控制 |
|---|---:|---:|
| 存活 | 38 | 39 |
| 最后和中途均停稳 | 38 | 38 |
| 满足 5 cm、0.15 rad 等精停条件 | 35 | 37 |
| 切换时双臂 jerk | 101.9 | 68.9 |
| 切换时腰部 jerk | 153.6 | 137.8 |
| 切换时腿部 jerk | 658.7 | 631.9 |
| 全程关节 jerk，略去初始 0.46 s | 360.4 | 346.4 |
| 停车指令满 0.50 s 后的关节 jerk | 27.5 | 33.7 |

jerk 以 50 Hz 采样的实际关节速度做二阶差分估计，单位 rad/s³。表中数值先按每回合对应关节和时间窗求均方根，再跨回合取中位数。切换窗从每次指令变化起取 19 个采样点。停车窗可能包含仍在执行的恢复步和微调，**停车后半段的抖动指标较旧版升高**。精停调用 P1.7E measures.summarize，包含双脚交替落地、最终双足停稳及中途停车要求。

## 复跑

从 training 目录执行，保留 p16、p17、p17e 的既有源码和参数。命令以下列新目录名保存结果，不覆盖原始记录。两段程序各使用 4 个 CPU 工作进程。

~~~powershell
$sim = '..\..\26_ECHO\.sim\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $sim -B p18/bridge_fit.py replay_soft --generations 20 --pop 10 --batch 3 --interval 4
& $sim -B p18/bridge_panel.py replay_panel --origin replay_soft --count 40 --seed 2152020
~~~
