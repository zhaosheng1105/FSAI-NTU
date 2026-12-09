# NTU FS-AI DDT · ZED 2i 仿真交接

[English](README.md)

这套代码在 Windows 上用 FSDS 2.2.0 模拟 ZED 2i 的双目 RGB 和内置 IMU，验证锥桶识别、测距、自车定位及五项 DDT 仿真流程。车载程序每次从零开始，只读取左右图像、原始陀螺仪和加速度计。仿真真值进入独立裁判和出界保护通道。传感器配置关闭了 GPS、GSS 和 LiDAR。

四个计分赛项均有通过的 FSDS 参考记录。Autonomous Demonstration 通过仿真动作检查。实车还需接入 RES 放行、VCU 的 AMI 与 50 ms CAN 握手、故障触发 EBS，并实现 Static Inspection A/B。 [2027 DDT 逐条规则与代码核对](docs/2027-ddt-rules-audit.md)

## 1. 安装

- 64 位 Windows、Git、PowerShell 7、64 位 Python 3.12。参考运行使用 Python 3.12.14。已装 `uv` 时，可以执行 `uv python install 3.12.14`。
- FSDS 需要支持 Vulkan 的显卡和驱动。参考机器使用 Windows 11 和 RTX 4060 Laptop GPU，计分配置使用 PyTorch 2.6.0 的 CUDA 12.6 wheel 及兼容的 NVIDIA 驱动。
- 初次安装会下载约 600 MB 的 FSDS、52 MB 的模型和 PyTorch CUDA 依赖。预留约 12 GB 磁盘空间。建议把检出目录放在本地短路径，例如 `D:\FSAI-NTU`。

```powershell
git clone https://github.com/zhaosheng1105/FSAI-NTU.git
cd FSAI-NTU
git switch --detach zed2i-ddt-v1.1
pwsh -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

如果 Python 装在自定义路径，在安装命令末尾加 `-Python 'C:\路径\python.exe'`。脚本查找 `py -3.12`、`uv` 或 PATH 中的 Python。安装生成独立的 `.venv`，按锁定版本安装依赖，从上游拉取仿真器和权重，并验证 SHA-256。CPU 可用 `-Compute cpu` 安装，用于检查环境和接口。闭环运行频率会随硬件变化。

| 第三方文件 | 上游来源 | 本地位置 |
| --- | --- | --- |
| FSDS Windows v2.2.0 | [官方发布](https://github.com/FS-Driverless/Formula-Student-Driverless-Simulator/releases/tag/v2.2.0) | `runs/downloads/fsds-v2.2.0-windows.zip` |
| YOLOv8m 锥桶权重 | [固定 Git 提交的模型文件](https://github.com/Zawar92/YOLOv5_FOSOCO_Dataset/blob/4ca67cd31555158ae45ca4e6814db8670147d582/datasets/yolov8/train_complete/weights/best.pt) | `runs/external_weights/zawar_fsoco_yolov8m.pt` |

浏览器下载时，把文件放到表中的位置，再运行安装命令。脚本会检查已有文件的哈希。详细清单在 [configs/assets.json](configs/assets.json)。原始资源由上游提供，安装流程无需训练数据集、ZED SDK、实体相机、ROS 或 Unreal Editor。

## 2. 跑仿真

先用约 20 秒的 Demonstration 检查安装，再跑 Skidpad 或全部任务。以下命令分别创建新的输出目录并自动检查结果。

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_ddt.ps1 -Mission demonstration
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_ddt.ps1 -Mission skidpad
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_ddt.ps1 -Mission all
```

加入 `-ShowWindow` 可看 1280 × 720 窗口。默认后台渲染相机，任务结束后关闭进程。一次只运行一个实例。全部任务依次运行，Trackdrive 约 6 分钟，五项合计约 10 至 12 分钟。用 `-RunDir 'runs/reproduction/my-run'` 可指定一个新的输出目录。

参数在 [configs/missions.json](configs/missions.json)。标准配置为 960 × 540 左右目、120 mm 基线、88° 水平视场、原始 IMU、12 Hz 请求频率和 YOLO 输入 640。Skidpad 用 1.85 m/s 目标速度、512 像素宽的视差计算及专用视觉地图。其他任务使用 640 像素的视差计算。

## 3. 验收与参考结果

每趟包含 `config/settings.json`、`camera.json`、`track.csv`，以及 `sequence` 中的 `summary.json`、逐帧位姿与控制记录、六轴 IMU、轨迹图和完整视频。命令以 `PASS` 和退出码 0 表示该趟通过。需要单独检查既有记录时运行：

```powershell
.\.venv\Scripts\python.exe scripts\verify_run.py results\reference\skidpad --mission skidpad
```

| 任务 | 独立裁判或流程结果 | 终点后停车 | 原始验证视频 |
| --- | --- | ---: | --- |
| Acceleration | 75 m，零撞锥 | 4.56 m | [视频](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-ddt-v1/acceleration.mp4) · [记录](results/reference/acceleration/sequence/summary.json) |
| Skidpad | 右、右、左、左，零撞锥，位置 RMSE 0.59 m | 2.61 m | [视频](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-ddt-v1/skidpad.mp4) · [记录](results/reference/skidpad/sequence/summary.json) |
| Skidpad 同配置复跑 | 右、右、左、左，零撞锥，位置 RMSE 0.50 m | 2.97 m | [视频](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-ddt-v1/skidpad-repeat.mp4) · [记录](results/reference/skidpad-repeat/sequence/summary.json) |
| Autocross | 1 圈，零撞锥 | 5.08 m | [视频](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-ddt-v1/autocross.mp4) · [记录](results/reference/autocross/sequence/summary.json) |
| Trackdrive | 10 圈，零撞锥 | 5.27 m | [视频](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-ddt-v1/trackdrive.mp4) · [记录](results/reference/trackdrive/sequence/summary.json) |
| Autonomous Demonstration | 转向扫动、停车、再次起步、请求仿真紧急制动后停稳 | — | [视频](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-ddt-v1/demonstration.mp4) · [记录](results/reference/demonstration/sequence/summary.json) |

完整验证视频与历史调试视频在 [GitHub Release](https://github.com/zhaosheng1105/FSAI-NTU/releases/tag/zed2i-ddt-v1)。[视频索引与哈希](results/video_manifest.json) 可将每个 MP4 对应到原始运行和随仓库提供的日志。历史结果保留当时版本的记录。复现命令使用交接版代码与预设。

如已安装 GitHub CLI，可批量下载所有原始 MP4。下载时会使用约 836 MB 流量。

```powershell
gh release download zed2i-ddt-v1 -R zhaosheng1105/FSAI-NTU --pattern '*.mp4' --dir results/videos
```

复现以完成赛项与通过裁判检查为准。FSDS 的图像采样与车辆物理实时运行，实际帧率、轨迹、过线时刻和 RMSE 会随机器负载和每次采样变化。发布的 MP4 和原始记录可以按哈希核对。实车 EBS、RES、VCU 与比赛现场验收另行验证。

交接时，我从空目录安装依赖，下载并校验 FSDS 和权重。首次检查的实际取图频率约 1.8 Hz，部分任务失效。后台短测恢复后复跑，Acceleration、Skidpad、Autocross 和 Demonstration 通过。Trackdrive 取图再次跌到约 1.6 Hz，独立裁判确认两圈，随后因失去跟踪目标结束。十圈通过视频来自参考运行。 [干净环境检查记录](results/clean-install/README.md)

## 4. 代码从哪里读

| 路径 | 职责 |
| --- | --- |
| [scripts/run_fsds_capture.ps1](scripts/run_fsds_capture.ps1) · [scripts/record_fsds_rgb.py](scripts/record_fsds_rgb.py) | 配置 FSDS、生成赛道、同步读取双目及关闭仿真器 |
| [scripts/drive_fsds_vision.py](scripts/drive_fsds_vision.py) · [scripts/vision_imu.py](scripts/vision_imu.py) | YOLO、双目里程计、惯性融合、视觉控制循环 |
| [scripts/skidpad_visual_odometry.py](scripts/skidpad_visual_odometry.py) · [scripts/skidpad_path.py](scripts/skidpad_path.py) | 锥桶跨帧关联、公开双圆几何、橙锥门校正和计圈 |
| [scripts/ddt_mission.py](scripts/ddt_mission.py) · [scripts/ddt_course.py](scripts/ddt_course.py) | 任务状态机、赛道配置和独立评分 |

Skidpad 调试时，重复分布的同色锥桶使定位沿圆周滑动。这样即使横向跟踪仍接近车道，估计过线位置也可能和真实位置错开数米。交接版在每趟跟踪同一只锥桶，以赛规圆弧与本次观测约束位姿，并用回到交叉区时的橙锥门校正。圈序及 25 m 停车限制按 [FS-AI 2027 D4](https://www.imeche.org/docs/default-source/1-oscar/formula-student/2027/rules/fs-ai-2027-rules.pdf#page=38) 检查。

## 5. 常见问题

- **Missing game files / global shader library**。确认 `runs/fsds_runtime/FSOnline/Content/Paks/FSOnline-WindowsNoEditor.pak` 完整存在。复制单个 EXE 无法运行。安装脚本会检查 PAK 和启动 EXE 的 SHA-256。
- **FSDS RPC unavailable**。查看本次运行目录下的 `config/runtime.log`，确认 Vulkan 驱动可用并关闭占用 41451 端口的旧 FSDS 实例。上游包自带的 UE4 运行库安装程序位于 `runs/fsds_runtime/Engine/Extras/Redist/en-us/UE4PrereqSetup_x64.exe`。
- **Skidpad 途中退出**。看 `summary.json` 的 `end_reason`、`mean_camera_hz` 和 `verified_finish_count`。1.85 m/s 的两趟参考运行实际图像频率约 9.6 和 9.9 Hz。使用 CUDA 配置和默认后台模式，关闭其他 FSDS 实例，等大文件安装或同步结束后再测。

可先跑 12 秒后台探测，检查实际取图频率。此命令会在时间上限停下：

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_fsds_capture.ps1 -RunDir runs\fps-check -Mission skidpad -VisionControl -Imu -SkidpadVisualMap -Speed 1.85 -FPS 12 -Frames 145 -Duration 12 -CaptureWidth 960 -CaptureHeight 540 -DisparityWidth 512 -DetectorSize 640
```
