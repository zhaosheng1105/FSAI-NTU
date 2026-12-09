# NTU FS-AI DDT · ZED 2i simulation handoff

[简体中文](README.zh-CN.md)

This project runs FSDS 2.2.0 on Windows to validate cone detection, stereo ranging, and localization using simulated ZED 2i stereo RGB and IMU data. The controller starts with fresh state on every run. It reads two RGB streams and raw acceleration and angular velocity. GPS, ground speed sensing, and LiDAR are disabled. The independent FSDS evaluator reads simulator truth for scoring and for stopping an out-of-bounds test.

The four scored driving missions have passing FSDS reference runs. Autonomous Demonstration also has a passing simulated motion sequence. See the [2027 DDT code and rule audit](docs/2027-ddt-rules-audit.md) for the evidence and the requirements that still need an ADS-DV integration, including RES start, AMI and VCU states, and EBS.

## 1. Install

- Use 64-bit Windows, Git, PowerShell 7, and 64-bit Python 3.12. The reference installation used Python 3.12.14. If you use uv, run `uv python install 3.12.14`.
- FSDS needs a Vulkan-capable GPU and driver. The reference machine used Windows 11 and an NVIDIA RTX 4060 Laptop GPU. The scoring presets use PyTorch 2.6.0 with CUDA 12.6 and a compatible NVIDIA driver.
- Allow about 12 GB of disk space. Setup downloads a 600 MB FSDS package, a 52 MB detector checkpoint, and the PyTorch CUDA wheels. Prefer a short local checkout path such as `D:\FSAI-NTU`.

```powershell
git clone https://github.com/zhaosheng1105/FSAI-NTU.git
cd FSAI-NTU
git switch --detach zed2i-ddt-v1.1
pwsh -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

The installer uses `py -3.12`, uv, or Python on PATH. To specify an executable, append `-Python 'C:\path\python.exe'`. The script creates `.venv`, installs locked dependencies, and checks SHA-256 hashes for the simulator and detector. Add `-Compute cpu` for an installation smoke test without CUDA inference. FSDS still needs a Vulkan-capable renderer.

| Upstream file | Source | Expected local path |
| --- | --- | --- |
| FSDS Windows v2.2.0 | [Official release](https://github.com/FS-Driverless/Formula-Student-Driverless-Simulator/releases/tag/v2.2.0) | `runs/downloads/fsds-v2.2.0-windows.zip` |
| YOLOv8m cone model | [Checkpoint at the pinned upstream commit](https://github.com/Zawar92/YOLOv5_FOSOCO_Dataset/blob/4ca67cd31555158ae45ca4e6814db8670147d582/datasets/yolov8/train_complete/weights/best.pt) | `runs/external_weights/zawar_fsoco_yolov8m.pt` |

For a manual download, put the files at those paths and rerun setup. The expected hashes are in [configs/assets.json](configs/assets.json). The simulation requires neither a physical ZED camera nor ZED SDK, ROS, Unreal Editor, or the training dataset.

## 2. Run

Start with the Demonstration smoke test. The Skidpad and full-suite commands use the same launcher and check their recorded scores when each mission finishes.

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_ddt.ps1 -Mission demonstration
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_ddt.ps1 -Mission skidpad
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_ddt.ps1 -Mission all
```

The default renders camera images in the background and closes FSDS after each mission. Add `-ShowWindow` for a 1280 × 720 window. Use one simulator instance at a time. The reference Trackdrive run took about six minutes, and the full suite typically takes about 10–12 minutes at comparable camera rates. Use `-RunDir 'runs/reproduction/my-run'` to choose a new output directory.

The exact parameters are in [configs/missions.json](configs/missions.json). The reference camera uses 960 × 540 RGB per eye, a 120 mm baseline, an 88° horizontal field of view, a 12 Hz request rate, and a YOLO input size of 640. The Skidpad preset enables the cone map, uses a target speed of 1.85 m/s, and computes disparity at 512 pixels wide. The other presets use 640 pixels for disparity.

## 3. Results and acceptance checks

Each run writes `config/settings.json`, `camera.json`, and `track.csv`. Its `sequence` directory contains the summary, per-frame poses and controls, raw IMU records, a trajectory plot, and the annotated driving video. The launcher prints `PASS` for each accepted scenario and exits with a nonzero status if any requested scenario fails. You can also validate an existing run.

```powershell
.\.venv\Scripts\python.exe scripts\verify_run.py results\reference\skidpad --mission skidpad
```

| Reference run | FSDS result | Stop past finish | Video and record |
| --- | --- | ---: | --- |
| Acceleration | 75 m, zero cone hits | 4.56 m | [Video](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-ddt-v1/acceleration.mp4) · [Record](results/reference/acceleration/sequence/summary.json) |
| Skidpad | Right, right, left, left, zero cone hits, 0.59 m pose RMSE | 2.61 m | [Video](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-ddt-v1/skidpad.mp4) · [Record](results/reference/skidpad/sequence/summary.json) |
| Skidpad repeat | Same lap order, zero cone hits, 0.50 m pose RMSE | 2.97 m | [Video](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-ddt-v1/skidpad-repeat.mp4) · [Record](results/reference/skidpad-repeat/sequence/summary.json) |
| Autocross / Sprint | One lap, zero cone hits | 5.08 m | [Video](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-ddt-v1/autocross.mp4) · [Record](results/reference/autocross/sequence/summary.json) |
| Trackdrive | Ten laps, zero cone hits | 5.27 m | [Video](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-ddt-v1/trackdrive.mp4) · [Record](results/reference/trackdrive/sequence/summary.json) |
| Autonomous Demonstration | Steering sweep, service stop, second drive, stop after a simulated emergency brake request | — | [Video](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-ddt-v1/demonstration.mp4) · [Record](results/reference/demonstration/sequence/summary.json) |

The [video release](https://github.com/zhaosheng1105/FSAI-NTU/releases/tag/zed2i-ddt-v1) includes 23 original recordings, including historical trials. Use the [video manifest](results/video_manifest.json) to find the corresponding run and SHA-256 hash. The following GitHub CLI command downloads all 23 videos, about 836 MB in total.

```powershell
gh release download zed2i-ddt-v1 -R zhaosheng1105/FSAI-NTU --pattern '*.mp4' --dir results/videos
```

Reproduction means running the pinned software and applying the same acceptance checks. FSDS renders frames and advances physics in real time, so frame times, trajectories, and localization errors vary. After a clean installation and a 10.25 Hz offscreen probe, Acceleration, Skidpad, Autocross, and the virtual Demonstration passed. Trackdrive suffered another camera-rate drop to about 1.6 Hz and ended after two laps. The ten-lap passing video is from the reference run. [Clean-install checks and repeat records](results/clean-install/README.md)

## 4. Code map

| Files | Responsibility |
| --- | --- |
| [scripts/run_fsds_capture.ps1](scripts/run_fsds_capture.ps1) · [scripts/record_fsds_rgb.py](scripts/record_fsds_rgb.py) | Configure and launch FSDS, generate fixtures, read stereo frames |
| [scripts/drive_fsds_vision.py](scripts/drive_fsds_vision.py) · [scripts/vision_imu.py](scripts/vision_imu.py) | YOLO, stereo odometry, raw IMU fusion, and the driving loop |
| [scripts/skidpad_visual_odometry.py](scripts/skidpad_visual_odometry.py) · [scripts/skidpad_path.py](scripts/skidpad_path.py) | Track cone identities across frames, constrain poses with the circle geometry, use the orange gate to correct pose, and count laps |
| [scripts/ddt_mission.py](scripts/ddt_mission.py) · [scripts/ddt_course.py](scripts/ddt_course.py) | Mission state machines, course fixtures, and the independent evaluator |

On Skidpad, the repeated pattern of cones can confuse localization along the circle while the vehicle is still near the lane center. The map tracks identities across frames in the current run and uses the known circle dimensions and the observed orange gate. The lap counter checks forward crossings at the estimated vehicle nose.

## 5. Troubleshooting

- **Missing game files or global shader library.** Check `runs/fsds_runtime/FSOnline/Content/Paks/FSOnline-WindowsNoEditor.pak`. Setup validates both the PAK and the executable.
- **FSDS RPC unavailable.** Read `config/runtime.log` in the run directory. Check the Vulkan driver and whether another FSDS instance has the default port 41451. The FSDS archive includes an Unreal prerequisite installer under `runs/fsds_runtime/Engine/Extras/Redist/en-us/`.
- **Skidpad exits before completing four laps.** Check `end_reason`, `mean_camera_hz`, and `verified_finish_count` in `summary.json`. Use CUDA inference and the default offscreen mode. Close other FSDS instances and let large downloads or sync jobs finish before testing.

Use this short command to measure camera throughput. It stops at the 12-second time limit.

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_fsds_capture.ps1 -RunDir runs\fps-check -Mission skidpad -VisionControl -Imu -SkidpadVisualMap -Speed 1.85 -FPS 12 -Frames 145 -Duration 12 -CaptureWidth 960 -CaptureHeight 540 -DisparityWidth 512 -DetectorSize 640
```
