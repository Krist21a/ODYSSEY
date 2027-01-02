# P2.0.2 运动与操作的独立物理复核

[常规配对结果和追加工况](holdout/report.md) · [逐回合统计](holdout/trials.csv) · [每次卸载与着地](holdout/landings.csv) · [影片 2016010 的独立复算](baseline/trials.csv)

## 复跑

在 training 下使用原仿真环境执行。默认最多三个进程，单机只处理现有轨迹。脚本不训练、不启动硬件。强制重算可以另存对应的受力文件后再启动。缓存通过轨迹与复算脚本的 SHA-256 校验。若更换柜体代码、MuJoCo 或模型，应先移走旧缓存。

```powershell
$py = '..\..\26_ECHO\.sim\Scripts\python.exe'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B p202/lab/run.py --all --workers 3
& $py -B p202/lab/report.py
& $py -B p202/lab/plot.py
```

单独运行 run.py 可重算常规留出组，--baseline 仅重算影片，--extra 仅重算困难与负对照。plot.py 依赖 Pillow 和 Windows 微软雅黑字体。摘要、CSV、清单都限定在 lab 内生成。

## 轨迹与受力文件

|组别|轨迹来源，相对于 training|复算输出，相对于 lab|
|---|---|---|
|常规留出 48 条|p202/run/test/traces/20841xx_P20、P201、P202.npz|holdout/forces/ 同名文件|
|追加 10 条|p202/run/test/traces/20162xx、20170xx_P202.npz|challenge/forces/ 同名文件|
|影片 P2.0|p201/run/release/traces/2016010_P20.npz|baseline/2016010_P20.npz|
|影片 P2.0.1|p201/run/release/movie.npz|baseline/movie.npz|
|影片 P2.0.2|p202/run/movie.npz|baseline/P202_movie.npz|

各组 manifest.json 记录输入、输出与复算依赖摘要。逐样本完全一致的项目见报告。轨迹不复制到本目录，重算需要原工程中的轨迹及 MuJoCo 资产。P2.0.2 的运动、接触和失败判定都在原仿真中发生。这里由传入的真实执行器目标重建同一条轨迹，不向骨盆施力，不直接写入设备状态。

|字段|含义|
|---|---|
|time2、time|物理步与控制步的秒数，采样间隔分别为 2 ms、20 ms|
|ground|物理步 × 左右脚 × 四个球 × 世界系 xyz，地面对 G1 的力，单位 N。零时刻为占位，后续以积分区间终点记时|
|moment_xy|每只脚 ΣFz·[x,y]，单位 N·m。除以该脚竖直力可得竖直力加权的接触中心，无载时未定义|
|touch、sphere_id、radius|物理步分球接触记录、几何编号、半径，零时刻接触为占位|
|momentum、angular|控制步的全身线动量与绕全身质心的角动量，单位 kg·m/s、kg·m²/s，世界坐标系|
|mass、weight|仅 G1 的质量和该回合的重力大小，单位 kg、N|
|cabinet、palms|世界系下柜体对 G1 合力，掌与门或杆的法向接触力，单位 N|
|other、extra_ground|额外设备接触及非足地面接触记录，JSON 字符串|
|source、hash、script|原轨迹文件、状态数组和 force.py 的 SHA-256|

## 影片样例与限制

样例的最后三次摆脚纵向净位移是同一只脚从卸载到再着地的前移量，与巡航时交替脚着地的前后间距定义不同。P2.0 为 18.5、10.5、3.0 厘米，P2.0.1 为 25.3、9.6、−1.3 厘米，P2.0.2 为 35.8、27.1、11.3 厘米。新版在 6.54 秒抬腕、6.80 秒最后着地、7.02 秒进入持续稳定双支撑、12.624 秒复电。这个回合不是留出样本。明确阈值下未出现额外卸载，不代表完全没有瞬间卸载、滚动或足滑。
