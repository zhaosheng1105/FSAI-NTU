# FS-AI DDT · ZED SDK Gen3

[English](README.md)

**AGX Xavier / Xavier NX 板载系统推荐**

ZED 2i 手持实测用 **Ubuntu 20.04 + JetPack 5.1.2 / Jetson Linux（L4T）35.4.1**。安装脚本会为这套系统选择 ZED SDK 5.2.3。 [NVIDIA JetPack 5.1.2](https://developer.nvidia.com/embedded/jetpack-sdk-512) · [手持实测指南](docs/jetson-xavier-zed2i.md)

本分支用 ZED SDK 的 Gen3 原生定位和 YOLOv8m 锥桶检测，在 Windows 上闭环验证 FSDS 的 DDT 赛项。传感器配置对应单台 ZED 2i 的双目和内置 IMU。每次启动都会重新初始化定位和赛道观测。

## 仿真结果与录像

| 赛项 | FSDS 判定 | 正式计时（s） | 定位 RMSE（m） | VISUAL INERTIAL | 资料 |
| --- | --- | ---: | ---: | ---: | --- |
| 直线加速 | 75 m 完赛 | 25.34 | 0.13 | 339/339 | [JSON](results/gen3-ddt/acceleration/sequence/summary.json) · [录像](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/acceleration.mp4) |
| 八字绕环 | 右、右、左、左 | 39.58 | 0.50 | 2227/2227 | [JSON](results/gen3-ddt/skidpad/sequence/summary.json) · [录像](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/skidpad.mp4) |
| Autocross / Sprint | 1 圈完赛 | 48.32 | 0.12 | 648/648 | [JSON](results/gen3-ddt/autocross/sequence/summary.json) · [录像](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/autocross.mp4) |
| Trackdrive | 10 圈完赛 | 416.04 | 0.78 | 5027/5028 | [JSON](results/gen3-ddt/trackdrive/sequence/summary.json) · [录像](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/trackdrive.mp4) |
| 自主驾驶演示 | 演示序列通过 | — | 0.11 | 215/215 | [JSON](results/gen3-ddt/demonstration/sequence/summary.json) · [录像](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/demonstration.mp4) |

点击赛项的动图可打开完整录像。

[逐帧记录和轨迹](results/gen3-ddt/README.md)

[Autocross 五次连续复测的帧率与负载记录](results/gen3-ddt/autocross-repeat.md)

### 直线加速

[![直线加速](results/gen3-ddt/acceleration/preview.gif)](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/acceleration.mp4)

### 八字绕环

[![八字绕环](results/gen3-ddt/skidpad/preview.gif)](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/skidpad.mp4)

### Autocross / Sprint

[![Autocross / Sprint](results/gen3-ddt/autocross/preview.gif)](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/autocross.mp4)

### Trackdrive

[![Trackdrive](results/gen3-ddt/trackdrive/preview.gif)](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/trackdrive.mp4)

### 自主驾驶演示

[![自主驾驶演示](results/gen3-ddt/demonstration/preview.gif)](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/demonstration.mp4)

## 安装和运行

使用 64 位 Windows、PowerShell 7、Python 3.12 和支持 CUDA、Vulkan 与 DirectML 的 NVIDIA GPU。先安装 ZED SDK 5.6.1 的 CUDA 12 / TensorRT 10 版本，再运行下面的命令。安装脚本下载并校验 FSDS 与模型，导出 FP32 ONNX，并安装 DirectML、SDK Python 绑定和模拟相机发流库。 [英文安装说明](README.md#install-on-windows)

```powershell
git clone --depth 1 --branch zed2i-only-ddt https://github.com/zhaosheng1105/FSAI-NTU.git
cd FSAI-NTU
pwsh -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_ddt.ps1 -Mission all -OnnxDevice 0
```

`-Mission` 可选择 `acceleration`、`skidpad`、`autocross`、`trackdrive`、`demonstration` 或 `all`。`-OnnxDevice` 填独显的 DirectML 编号，测试笔记本的 RTX 4060 对应 `1`。默认离屏运行，结束后关闭 FSDS。如需窗口，加 `-ShowWindow`。

如果 SDK 提示内存不足、无法创建关键帧，检查 Windows 任务管理器的「已提交」内存余量。位姿不可用时控制器制动，连续仅用惯性定位达 350 ms 时结束本趟仿真。

## 代码流程

FSDS 把双目与独立时间戳的六轴 IMU 送进原生 SDK。桥接使用 SDK 自带的 960 × 540 标定，并把与画面时间对应的位姿换算到车身坐标系。YOLO 与双目视差给出锥桶位置，用于跟踪赛道和识别门线。Skidpad 采用 640 × 360 的仿真采图分辨率，使用规则公布的圆环尺寸和本次观测到的门线来生成跟踪路径。 [各赛项运行参数](configs/missions.json)

FSDS 真值仅用于独立评分和出界终止。实车的 Static Inspection A/B、RES、AMI、CAN/VCU 和物理 EBS 需要在车辆上验证。 [2027 赛规覆盖](docs/2027-ddt-rules-audit.md)
