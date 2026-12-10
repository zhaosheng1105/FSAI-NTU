# ZED SDK Gen3 · FSDS Autocross

[English](README.md)

这个分支在 Windows 上让 ZED SDK 5.6.1 的 Gen3 原生双目惯性定位接管 FSDS 2.2.0 的 Autocross 闭环。仿真使用 SDK 的 ZED 2 兼容配置，双目分辨率为 960 × 540，基线为 120 mm。控制只使用双目图像和原始 IMU。FSDS 独立评估器用真值评分和判定出界终止。

## 测试结果

| 配置 | 完赛计时（s） | XY 定位 RMSE（m） | 航向 RMSE（°） | 赛道中心偏差 P95（m） | 闭环频率（Hz） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gen3 原生双目 + IMU | 48.99 | 0.13 | 0.17 | 0.34 | 11.65 |
| `zed2i-ddt-v1.2`，同 DirectML 检测后端 | 47.01 | 5.82 | 9.68 | 0.53 | 11.30 |
| `zed2i-ddt-v1.2`，默认 PyTorch 检测后端 | 46.97 | 5.42 | 7.72 | 0.64 | 8.17 |

三趟均完成一圈、零撞锥，且车身中心全程未出界。Gen3 的 647 个控制帧全部使用 `VISUAL INERTIAL` 位姿。同后端对照使用同一赛道、FP32 YOLO 权重、DirectML 后端及控制参数。Gen3 和 v1.2 的实际 IMU 采样约为 304 Hz 和 64 Hz。定位 RMSE 在各自起点坐标系内对比估计和 FSDS 真值，赛道中心偏差 P95 衡量车实际怎么走。结果覆盖这条仿真 Autocross 赛道。

[轨迹和误差图](results/autocross-gen3/comparison.png) · [对比数据和逐帧记录](results/autocross-gen3/README.md)

## 安装与复跑

1. 使用 64 位 Windows、PowerShell 7、Python 3.12，以及支持 Vulkan、CUDA 和 DirectML 的 NVIDIA 显卡。安装步骤会下载并校验 FSDS 与 YOLO 权重。按英文版的安装命令安装 [FSDS、ZED SDK、Python 依赖和发流库](README.md#install-on-windows)。
2. 在仓库根目录运行下面的命令。将 `-OnnxDevice` 改成独显的 DirectML 适配器编号，参考机的 RTX 4060 为 `1`。默认离屏，结束后关闭 FSDS。加 `-ShowWindow` 可使用 1280 × 720 窗口。
3. 输出写到 `runs/reproduction`。启动器会校验完赛条件与在线 `VISUAL INERTIAL` 记录。若要复跑同后端的标签基线，使用 [基线复跑命令](README.md#run)。

```powershell
git clone --depth 1 --branch zed2i-gen3-autocross https://github.com/zhaosheng1105/FSAI-NTU.git
cd FSAI-NTU
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_gen3_autocross.ps1 -OnnxDevice 0
```

桥接会先把 FSDS 双目重投影到保留的 SDK 标定，再通过本机 IPC 将图像和独立时间戳的六轴 IMU 送给 SDK。拿到对应帧的位姿后，换算为车身位姿供锥桶控制使用。跟踪不可用时会制动。本次关闭 Area Memory。 [在线桥接代码](scripts/live_zed_fsds.py) · [虚拟相机标定](configs/zed-sdk-5.6.1-fsds-optics.json)

若 SDK 报关键帧创建失败且提示内存不足，先检查 Windows 任务管理器的「已提交」内存并关闭其他占用较高的应用。