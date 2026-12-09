# 干净环境检查

Windows 11，RTX 4060 Laptop GPU，64 位 Python 3.12.14，PyTorch 2.6.0+cu126。按根目录的 `setup.ps1` 从空目录创建虚拟环境并从上游下载资源。依赖检查、CUDA 检查、FSDS 可执行文件和着色器包校验、YOLO 权重校验均通过。五项任务都启动了 FSDS 并读到同步的双目图像和 IMU。

| 初次复跑 | 实际图像频率 | 本趟结果 |
| --- | ---: | --- |
| [Acceleration](acceleration.json) | 1.77 Hz | 75 m 完成，终点后 3.78 m 停稳 |
| [Skidpad](skidpad.json) | 1.79 Hz | 首圈出界，2 次撞锥 |
| [Autocross](autocross.json) | 1.79 Hz | 中途持续丢失跟踪目标 |
| Trackdrive | 约 1.7 Hz | 主动中止，用于排查图像更新率 |
| [Autonomous Demonstration](demonstration.json) | 1.75 Hz | 完成转向扫动、停车和仿真紧急制动流程 |

参考通过记录位于 [results/reference](../reference)。Skidpad 两次成功复跑的实际图像频率分别为 9.58 Hz 和 9.87 Hz。稍后在同一安装目录分别做了 12 秒短测，后台为 [10.25 Hz](offscreen-probe.json)，窗口模式为 [6.33 Hz](windowed-probe.json)。短测在时间上限结束，只用于测图像频率。

实际频率以 `summary.json` 的 `mean_camera_hz` 为准。`-FPS 12` 设置的是图像请求目标频率和视频编码帧率。
