# 夜隼　｜　第三版视觉设计

**预览**　打开 [index.html](index.html)，可拖动模型或选择正面、侧面、背面。展示页与 72 张转台图均可离线使用。压缩包请完整解压。编辑时用 Blender 4.5 LTS 打开 [ODY01_V03.blend](ODY01_V03.blend)，空格回放动作，F12 渲染当前镜头。

**设计**　头冠到下颌高 214 毫米，白色头壳最宽处约 164 毫米，前后约 198 毫米。侧盖、颈部和外覆玻璃不计入这组尺寸。面罩保留一道紫光，机身无字母、数字、徽标和图片贴花。紫色集中在肩部、膝部和关节边缘。舱壁与货箱的场景标记独立于机器人。

|图像|观察重点|
|---|---|
|[头部轮廓](Profile.png)|同一站姿的正面、斜前方和右侧|
|[正交三视图](V03_Ortho.png)|肩部轮廓、前臂护板和背部散热模块|
|[4K 主图](V03_Cover.png)|舱内第 94 帧，08 号相机|
|[玻璃面罩](V03_Face.png)|第 49 帧，07 号相机|
|[整机](V03_Tower.png)|第 48 帧，09 号相机|
|[上半身](V03_Near.png)|第 92 帧，10 号相机|

**可编辑工程**　场景中的 VESPER 集合含刚体、机构、头部、胸腹与四肢。头部位于 Optical enclosure 子集合。展示时如看不到曲面玻璃反射，请切换 Cycles 渲染。工程已打包地球纹理和授权信息，播放不需要外部插件。若设备不支持 OptiX，可在 Cycles 中选择 CPU 和 OpenImageDenoise。

**复核**　[检查结果](ODY01_V03_check.json)包含白色头壳几何尺寸、机器人文字及图片材质数量和逐帧位姿误差。工程沿用 P1 的空手预演，25 帧每秒，第 1–251 帧。环视只旋转视觉模型。新外壳未计入物理质量、惯量与碰撞体，没有启动训练。

如需重新输出，可在 ODY01_V03 文件夹的上一级目录执行以下 PowerShell 命令。生成命令会替换同名输出，请先另存手动修改。

```powershell
$bl = 'D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe'
& $bl -b --factory-startup --python-exit-code 1 -P ODY01_V03\build.py -- bay save final Cover Face Tower Near
& $bl -b --factory-startup --python-exit-code 1 -P ODY01_V03\build.py -- sheet
& $bl -b --factory-startup --python-exit-code 1 -P ODY01_V03\build.py -- spin
& $bl -b --factory-startup --python-exit-code 1 ODY01_V03\ODY01_V03.blend -P ODY01_V03\verify.py
```

基础机械结构与动画骨架来自 [Unitree G1 / MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_g1)，保留 [Unitree Robotics 许可](../assets/unitree_g1/LICENSE)。地球表面使用 [NASA GSFC / SVS Blue Marble](https://science.nasa.gov/svs/blue-marble-a-seamless-image-mosaic-of-the-earth-wms/) 地图。
