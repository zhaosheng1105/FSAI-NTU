# FS-AI DDT · ZED SDK Gen3

[简体中文](README.zh-CN.md)

**Recommended on-board system for the physical ZED 2i test on AGX Xavier or Xavier NX**

Ubuntu 20.04 with **JetPack 5.1.2 / Jetson Linux (L4T) 35.4.1**. The setup script selects ZED SDK 5.2.3 for this release. [NVIDIA JetPack 5.1.2](https://developer.nvidia.com/embedded/jetpack-sdk-512) · [Handheld test guide (中文)](docs/jetson-xavier-zed2i.md)

Windows closed-loop FSDS validation with native ZED SDK Gen3 localization and YOLOv8m cone detection. The sensor configuration represents one ZED 2i with its stereo cameras and onboard IMU. The same pipeline runs every supported mission and starts each run with fresh state.

## Simulation results and recordings

| Mission | FSDS outcome | Timed result (s) | Position RMSE (m) | VISUAL INERTIAL | Record |
| --- | --- | ---: | ---: | ---: | --- |
| Acceleration | 75 m finished | 25.34 | 0.13 | 339/339 | [JSON](results/gen3-ddt/acceleration/sequence/summary.json) · [Video](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/acceleration.mp4) |
| Skidpad | R, R, L, L | 39.58 | 0.50 | 2227/2227 | [JSON](results/gen3-ddt/skidpad/sequence/summary.json) · [Video](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/skidpad.mp4) |
| Autocross | 1 lap finished | 48.32 | 0.12 | 648/648 | [JSON](results/gen3-ddt/autocross/sequence/summary.json) · [Video](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/autocross.mp4) |
| Trackdrive | 10 laps finished | 416.04 | 0.78 | 5027/5028 | [JSON](results/gen3-ddt/trackdrive/sequence/summary.json) · [Video](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/trackdrive.mp4) |
| Autonomous Demonstration | Motion sequence passed | — | 0.11 | 215/215 | [JSON](results/gen3-ddt/demonstration/sequence/summary.json) · [Video](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/demonstration.mp4) |

Select an animated preview to open the full recording.

[Per-frame evidence and trajectories](results/gen3-ddt/README.md)

[Five consecutive Autocross runs with frame timing and host load](results/gen3-ddt/autocross-repeat.md)

### Acceleration

[![Acceleration](results/gen3-ddt/acceleration/preview.gif)](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/acceleration.mp4)

### Skidpad

[![Skidpad](results/gen3-ddt/skidpad/preview.gif)](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/skidpad.mp4)

### Autocross

[![Autocross](results/gen3-ddt/autocross/preview.gif)](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/autocross.mp4)

### Trackdrive

[![Trackdrive](results/gen3-ddt/trackdrive/preview.gif)](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/trackdrive.mp4)

### Autonomous Demonstration

[![Autonomous Demonstration](results/gen3-ddt/demonstration/preview.gif)](https://github.com/zhaosheng1105/FSAI-NTU/releases/download/zed2i-gen3-ddt-validation/demonstration.mp4)

## Install on Windows

Use 64-bit Windows, PowerShell 7, Python 3.12 and a CUDA-capable NVIDIA GPU with Vulkan and DirectML support. Install Stereolabs **ZED SDK 5.6.1 for CUDA 12 / TensorRT 10** and its CUDA prerequisites. If the SDK is in a custom location, set `$env:ZED_SDK_ROOT_DIR` to its installation directory. [SDK download](https://www.stereolabs.com/developers/release) · [Windows installation](https://docs.stereolabs.com/docs/development/zed-sdk/windows/)

```powershell
git clone --depth 1 --branch zed2i-only-ddt https://github.com/zhaosheng1105/FSAI-NTU.git
cd FSAI-NTU
pwsh -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

Setup verifies FSDS 2.2.0 and the cone checkpoint, exports YOLOv8m to FP32 ONNX, and installs the pinned DirectML runtime, SDK Python bindings and simulator sender. [Asset versions and checksums](configs/assets.json) · [Stereolabs simulator extension](https://github.com/stereolabs/zed-isaac-sim)

## Run

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_ddt.ps1 -Mission autocross -OnnxDevice 0
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_ddt.ps1 -Mission all -OnnxDevice 0
```

The supported entries are `acceleration`, `skidpad`, `autocross`, `trackdrive`, `demonstration`, and `all`. Set `-OnnxDevice` to the DirectML index of the discrete GPU. It was `1` on the reference laptop. FSDS renders offscreen and closes after each run. Use `-ShowWindow` for a 1280 × 720 window and `-RunDir` to set an output directory. The launcher verifies the independent outcome, onboard finish count, and active Gen3 visual-inertial tracking.

If the SDK reports memory limitations when creating keyframes, check available **Committed** memory in Windows Task Manager. The runner requires a time-matched, usable pose before it moves the car. It applies the Above Normal priority class and opts out of Windows CPU power throttling for the FSDS, controller and SDK processes. An unavailable pose commands braking. An inertial-only interval of 350 ms ends the simulation run with full brake.

## Pipeline

The SDK uses native Gen3 visual–inertial odometry and the stock 960 × 540 virtual camera calibration, with Area Memory disabled. The bridge reprojects the two FSDS images to that profile, sends them with independent six-axis IMU samples over local IPC, and converts each timestamp-matched SDK pose to the vehicle frame. YOLOv8m and stereo disparity provide local cone positions for steering and timing gates. Skidpad captures at 640 × 360 and follows a path built from the published circle dimensions and the current run's gate observations. [Mission presets](configs/missions.json)

FSDS truth is reserved for independent scoring and the simulator's out-of-bounds stop. The code exercises the four scored dynamic missions and the simulated Autonomous Demonstration. Physical Static Inspection A/B, RES, AMI, CAN/VCU and the physical EBS remain vehicle integration work. [2027 rule mapping](docs/2027-ddt-rules-audit.md) · [Official FS-AI rules](https://imeche-formula-student-2027.eventsairsite.com/rules)
