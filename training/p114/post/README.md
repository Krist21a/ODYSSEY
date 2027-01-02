# 《最后的值班者》画面合成与声音

在 27_ODYSSEY 的 training 文件夹运行。默认读取 p114/shot/frames 与 p114/source/raw 内按全局帧号从 0000 起命名的图像。运行时保存原始文件，编码只在校验通过后更新本目录的成片。更换机位或动作时先重建对应画面、轨迹和声音。需要 Windows 上的世纪哥特体、微软雅黑 Light、Segoe UI 与 Segoe UI Light，另用 NumPy、Pillow 与 imageio-ffmpeg。

~~~powershell
$sim = '..\..\26_ECHO\.sim\Scripts\python.exe'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
& $sim -B p114/post/sound114.py
& $sim -B p114/post/sound114.py --check
& $sim -B p114/post/cut114.py --cards
& $sim -B p114/post/cut114.py --sample 39 126 230 310 350 420 590 674
& $sim -B p114/post/cut114.py --cover 600
& $sim -B p114/post/cut114.py --check
~~~

## 声音

[audit114.py](audit114.py) 从四份 P1.13 的原始轨迹独立提取落地和施力时刻，核验 qpos、qvel、ctrl 指纹，并交叉检查抽样后的画面位置与状态。落地要求连续 3 个离地采样和随后 2 个接触采样。真实落地时刻在原始 50 Hz 记录上确定，允许落在 25 fps 画面的半帧处。落地至其后 60 ms 的最大法向载荷影响金属脚垫声的强度，关节速度调制伺服声，相机距离影响衰减与左右声像。受推的声响表示仿真外力作用，没有假定压力泄漏、气流或工具接触。示意性的通风、结构、金属摩擦、冲击、反射和混响均为本地程序合成，无旁白、音乐或采样曲目。声场服务于影片，未经实际声学测量。

声轨 [LastShift.wav](LastShift.wav) 为 48 kHz 双声道 16 位 PCM，长 1,344,000 个采样点。事件按从零起算的全局样本号保存在 [events.json](events.json)。AAC 解码可含尾部静音填充，以 MP4 的 28.00 秒时基为准。

## 画面

有效画面 1920 × 804，居中于 1920 × 1080，两侧保持完整视场，上下黑边各 138 像素。帧号从零开始。第 300 至 319 帧由右向左，第 320 至 409 帧显示整幅仿真画面，第 410 至 429 帧由左向右恢复。分界左侧始终为电影画面，右侧始终为 MuJoCo 原画。纯仿真画面只加右上角标识。两端对齐边界时白线离开画幅。中间线芯 2 像素，辉光宽度限制在距离分界线 12 像素以内。电影层的整体现有参数见 [grade.json](grade.json)，单镜头字段覆盖全局配置。片尾在第 650 至 699 帧。

合成使用 H.264 High、BT.709、yuv420p 和 AAC 双声道。编码时保存全部画面的 160 × 90 对照图。程序完整解码每一帧并核对缩略内容、帧数、纯黑边、画面连续性、时长、音轨及峰值。可在无原始画面缓存的情况下，以 --check 复核成片、reference.npz 和 master.json。
