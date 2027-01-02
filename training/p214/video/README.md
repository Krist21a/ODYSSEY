# ASTERIA · P2.1.4  原速回放

四段均从本机 MuJoCo 仿真记录渲染，1920 × 1080，H.264，BT.709，无音轨。影片使用物理回合的时间。为清楚观察指尖，渲染器附加无碰撞的背景板、地面参考刻度和补光。柜灯读取实录互锁状态。

| 文件 | 时长 | 读法 |
|---|---:|---|
| [Contact214.mp4](Contact214.mp4) | 14.36 秒，25 fps | 左侧为《十二年后》第二版供电箱回合的固定手，右侧为 P2.1.4 五指手。画面在两侧各自的原回合 12.40 秒开始。看视频第 8.65–8.99 秒的夹持。 |
| [Macro214.mp4](Macro214.mp4) | 4.80 秒，50 fps | 原回合 19.40–24.20 秒。第 1.65–1.99 秒拇指与中指对置，无名指助推。每帧对应一个 20 ms 控制周期。 |
| [Fingers214.mp4](Fingers214.mp4) | 11.40 秒，25 fps | 举臂、分指屈伸、对合和舒展。两机位观察同一只手，图表显示测得的关节角。 |
| [Joint214.mp4](Joint214.mp4) | 12.20 秒，25 fps | 十个指关节逐一收到独立指令。其他关节可存在小幅动态响应。 |

主片左右两侧使用相对柜体相同的相机位姿、视场角与时钟。两条记录各自连续，未按接触事件移动时间轴。25 fps 取 50 Hz 实录每隔一个样本的姿态，50 fps 逐样本显示。无插帧或手部修姿。演示片与操作片来自不同回合。

主片下方显示截至当帧、近 40 ms 各通道法向力峰值。峰值的发生时刻可能不同，不能据此判断共同夹持。右上累计对向时长由 `checks/take/trace.npz` 中的同时接触判据按 2 ms 逐次累计。微距图表展示过去 2 秒的 500 Hz 法向力及当前采样值，食指和小指没有承载拨板力。仿真中的力读数供离线诊断。抓持对象为铰接拨板，独立复核见 [summary.json](../checks/take/summary.json)。

## 复跑

在工程的 `training` 目录打开 PowerShell，使用已安装项目依赖的 Windows 环境。复跑检查要求原始记录位于 `films/AfterTwelveYears_II/take.npz`、`training/p214/run/take.npz` 与 `training/p214/digits/`。已有 `checks/take` 可跳过第一条独立复核命令。

```powershell
$python = '..\..\26_ECHO\.sim\Scripts\python.exe'
& $python -B p214/audit214.py p214/run/take.npz
& $python -B p214/compare214.py
& $python -B p214/compare214.py --macro
& $python -B p214/compare214.py --demo
& $python -B p214/compare214.py --demo --source p214/digits/isolation.npz
```

同名 `.json` 记录素材校验值、相机、时刻和每帧数据，`.npz` 为编码前逐帧缩略图，`.qc.json` 为解码检查。验证时逐帧解码，将缩略图与编码前结果在 RGB 0–255 量程上比较，每帧平均绝对误差须小于 4。若重生成复核档案后哈希改变，需重新渲染以建立新的文件对应关系。

```powershell
foreach ($name in 'Contact214','Macro214','Fingers214','Joint214') {
    & $python -B p214/compare214.py --verify $name
}
```
