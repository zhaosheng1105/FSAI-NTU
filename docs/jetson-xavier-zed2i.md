# Jetson Xavier + ZED 2i 手持实测

本分支使用实体 ZED 2i 的双目深度和 IMU，沿用仿真分支的 YOLOv8m 锥桶权重。程序记录相机定位轨迹、锥桶的局部与世界坐标，并在蓝、黄两侧有足够深度观测时绘制前方中心线。测试只需要 Jetson Xavier、ZED 2i 和摆放好的锥桶。

## 1. 推荐的 Jetson 板载系统

| 项目 | ZED 2i 手持实测推荐 |
| --- | --- |
| 设备 | Jetson AGX Xavier 或 Xavier NX |
| 板上操作系统 | Ubuntu 20.04 |
| NVIDIA 软件套件 | JetPack 5.1.2 |
| Jetson Linux（L4T） | 35.4.1，用于匹配 ZED SDK |
| 相机 SDK | ZED SDK 5.2.3，支持 Gen3 视觉惯性定位 |

JetPack 是 NVIDIA 的软件套件，包含 Jetson Linux 和 CUDA、TensorRT 等组件。Jetson Linux 也叫 L4T，它用 Ubuntu 作为系统基础，并提供这块板子的内核和驱动。安装脚本根据 **板上的 L4T 版本** 选择 ZED SDK。 [NVIDIA JetPack 5.1.2](https://developer.nvidia.com/embedded/jetpack-sdk-512) · [ZED SDK 5.2 下载](https://www.stereolabs.com/developers/release/5.2)

Xavier 的最后一版官方系统是 JetPack 5.1.8 / L4T 35.7.0，底层同样为 Ubuntu 20.04。本分支为上表的 35.4.1 提供 ZED SDK 一键安装。已装 35.7.0 或其他 L4T 35.x 时，先按下表检查现有 SDK 和匹配的安装包。 [Xavier 最后一版官方系统](https://developer.nvidia.com/embedded/jetson-linux-r357) · [ZED SDK 平台兼容表](https://docs.stereolabs.com/docs/development/zed-sdk/supported-platforms)

Ubuntu 24.04 可以用于通过 SSH 操作 Jetson 的电脑。Xavier 板上的官方系统使用 Ubuntu 20.04，板上运行 24.04 时，安装脚本会在配置前退出并报告系统版本。

在 **Xavier 板上** 执行以下命令，查看板型、L4T 和 Ubuntu 版本。

```bash
tr -d '\0' </proc/device-tree/model
echo
cat /etc/nv_tegra_release
cat /etc/os-release
```

| 板上 L4T | 安装脚本选择 | 定位 |
| --- | --- | --- |
| 35.4.x | ZED SDK 5.2.3 | Gen3 |
| 35.3.x | ZED SDK 5.0.7 | Gen3 |
| 35.2.x / 35.1.x | ZED SDK 4.2.5 | Gen2 |
| 其他 35.x | 使用板上已安装的 SDK，或提供与 L4T 匹配的厂商安装包 | 以 SDK 提供的模式为准 |

验收指定 Gen3 时，运行命令加 `--require-gen3`。旧版 SDK 要按对应的 JetPack/L4T 下载。 [ZED SDK 5.0](https://www.stereolabs.com/developers/release/5.0) · [ZED SDK 4.2](https://www.stereolabs.com/developers/release/4.2)

## 2. 拉取分支并配置环境

在 Jetson 上以普通用户运行。首次配置需要联网、可用的 `sudo` 以及数 GB 剩余空间。已有克隆可以直接用 `git fetch origin jetson-xavier-zed2i-field-test` 后切换到该远端分支。

```bash
git clone --depth 1 --branch jetson-xavier-zed2i-field-test https://github.com/zhaosheng1105/FSAI-NTU.git
cd FSAI-NTU
bash setup_jetson.sh --check
bash setup_jetson.sh
```

脚本安装 Ubuntu 运行库，检测或安装 ZED SDK，在 `runs/jetson/` 创建 Python 环境，并下载、校验原始锥桶权重后导出动态 ONNX。最后用合成画面跑一次模型推理。可以重复执行。SDK 若已安装，脚本默认复用。需要指定匹配的安装包时用 `bash setup_jetson.sh --sdk-installer /path/to/ZED_SDK.run`。已有仿真分支导出的动态 ONNX 时，可用 `bash setup_jetson.sh --model /path/to/zawar_fsoco_yolov8m.onnx` 跳过权重下载和导出。 [Stereolabs Jetson 安装说明](https://docs.stereolabs.com/docs/development/zed-sdk/linux/work-with-nvidia-jetson/)

## 3. 接相机并做三趟测试

把 ZED 2i 直接插到 Jetson 的 USB 3 口，用 `lsusb -t` 查看是否以 `5000M` 或更高速度连接。首次打开这台相机时保持联网，让 SDK 下载出厂标定。关闭正在占用相机的 ZED Explorer、Depth Viewer 等程序。运行时，前几秒让相机保持静止，并朝向有纹理、有光照的区域，等终端开始记有效位姿再走动。 [ZED 相机首次启动说明](https://support.stereolabs.com/articles/7137707731-getting-started-with-your-zed-camera)

```bash
# 先检查相机与位姿
bash run_jetson.sh --pose-only --require-gen3 --seconds 15

# SSH 或无屏幕，运行 60 秒并保存数据
bash run_jetson.sh --require-gen3 --seconds 60

# Jetson 有桌面时，显示实时检测及俯视图，按 q 或 Esc 退出
bash run_jetson.sh --require-gen3 --show
```

1. **静止。** 上电后停在地面标记处 5–10 秒。终端的有效位姿计数应持续增长，静止时坐标应大致稳定。
2. **走直线再回到同一点。** 手持相机朝前慢走约 5 m，停 2 秒，然后走回起点。观察 `trajectory.png` 的方向、尺度及回到起点的偏差。若相机转身，回到原处时尽量让镜头回到初始位置和高度。起终点距离只有在回到同一位置时才可作为本趟闭合误差。
3. **穿过锥桶走廊。** 蓝色摆在前进方向左侧、黄色摆在右侧，各摆 3–4 个，推荐宽约 3 m、纵向间距约 2–3 m，从距最近锥桶约 2 m 处开始。保持两侧同时入镜，先站立观察框和距离，再慢走并转一个小弯。绿色中心线应在两排之间。若左右颜色换了，运行时加 `--left-color yellow`。可临时遮住一侧，确认当帧观测不足时中心线消失。

## 4. 取回数据

每次运行生成一个 `runs/jetson/field/<时间>/` 目录。SSH 会话可在另一个终端用 `scp -r` 取回整趟数据。

| 文件 | 内容 |
| --- | --- |
| `latest.jpg` | 最新保存的相机检测框和俯视图。约每秒更新，有效中心线为绿色 |
| `trajectory.csv` | 每个采集帧的时间戳、跟踪及融合状态、有效标记、世界坐标和四元数。无效帧保留状态，坐标留空 |
| `trajectory.png` | 有效位姿的等比例世界 XY 轨迹、起终点和标尺 |
| `detections.jsonl` | 每个推理帧的检测框、分数、锥桶坐标和中心线。深度缺失为 `null`，中心线缺失为 `[]` |
| `summary.json`、`session.json` | 有效位姿及中心线帧数、起终点水平间距、设备和配置 |

世界坐标以本次启动位置附近为原点，借助重力对齐。相机坐标的轴为前、左、上，单位为米。俯视图会用相机位姿把结果转为水平前、左坐标。中心线每次仅使用同一帧内两侧有有效深度的锥桶，在前方的共同观测范围内插值。每侧至少要有两个锥桶，默认接受 1.4–6 m 的左右宽度和最多 5 m 的同侧插值间隔。橙色锥桶仍会记录，适合观察门线。

定位用 ZED SDK 原生的双目和 IMU。深度由 ZED SDK 计算，YOLO 默认用 ONNX Runtime CPU 推理。采集会在推理期间继续，推理线程空闲时再处理新帧；定位帧数与检测帧数可以不同。如果 Xavier 上推理延迟较高，先试 `--imgsz 320`。远处小锥桶漏检时可以提高到 `--imgsz 480`，再看终端延迟和实际检出情况。

如果相机打不开，先查 USB 速度和供电，再用 ZED Diagnostic 确认 SDK 能看到相机。若定位有效但始终没有中心线，先看 `latest.jpg` 和 `detections.jsonl` 里两色是否各有至少两个有效深度点，再核对颜色顺序、走廊实际宽度与间距、相机俯仰及环境光。
