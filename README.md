# ZED SDK Gen3 · FSDS Autocross

[简体中文](README.zh-CN.md)

This branch runs the official ZED SDK 5.6.1 Gen3 stereo-inertial tracker in the FSDS 2.2.0 Autocross control loop on Windows. It uses a virtual ZED 2 profile with 960 × 540 stereo and a 120 mm baseline. Two camera streams and the raw IMU are the only controller inputs. The independent FSDS evaluator uses simulator truth for scoring and out-of-bounds termination.

## Results

| Configuration | Timed lap (s) | XY RMSE (m) | Heading RMSE (°) | Cross-track P95 (m) | Control rate (Hz) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gen3 native stereo + IMU | 48.99 | 0.13 | 0.17 | 0.34 | 11.65 |
| `zed2i-ddt-v1.2`, matched DirectML detector | 47.01 | 5.82 | 9.68 | 0.53 | 11.30 |
| `zed2i-ddt-v1.2`, default PyTorch detector | 46.97 | 5.42 | 7.72 | 0.64 | 8.17 |

Each configuration completed one lap with zero cone hits and zero frames with the vehicle center beyond the course. All 647 Gen3 control frames used `VISUAL INERTIAL` poses. The matched comparison used the same course, FP32 YOLO weights, DirectML backend and control settings. The observed IMU rates were about 304 Hz for Gen3 and 64 Hz for v1.2. XY RMSE compares each estimate with FSDS truth in the run's start frame. Cross-track P95 describes the actual driven path relative to the course centerline. The measurements cover this simulated Autocross course.

[Trajectory and error plot](results/autocross-gen3/comparison.png) · [Comparison data and per-run logs](results/autocross-gen3/README.md)

## Install on Windows

Use 64-bit Windows 10/11, PowerShell 7, Git, 64-bit Python 3.12 and a Vulkan-, CUDA- and DirectML-capable NVIDIA GPU. The reference machine used an RTX 4060 Laptop GPU. The base setup downloads and verifies the FSDS package and the YOLOv8m checkpoint. [Asset versions and checksums](configs/assets.json)

```powershell
git clone --depth 1 --branch zed2i-gen3-autocross https://github.com/zhaosheng1105/FSAI-NTU.git
cd FSAI-NTU
pwsh -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

Install the Windows **ZED SDK 5.6.1, CUDA 12 / TensorRT 10**. The default SDK directory is `C:\Program Files (x86)\ZED SDK`. If it is installed elsewhere, set `$env:ZED_SDK_ROOT_DIR` to that directory before running. Install its Python 3.12 wheel and the detector dependencies in the checkout. [ZED SDK download](https://www.stereolabs.com/developers/release) · [ZED Python API](https://docs.stereolabs.com/docs/development/api-languages/python)

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --no-deps onnx==1.17.0 https://download.stereolabs.com/py/pyzed-5.6-cp312-cp312-win_amd64.whl
& $python -m pip install --no-deps --target runs/ort_dml onnxruntime-directml==1.23.0
& $python -c "from ultralytics import YOLO; YOLO('runs/external_weights/zawar_fsoco_yolov8m.pt').export(format='onnx', imgsz=640, opset=17, dynamic=True, simplify=False, half=False, device='cpu')"
```

Download the Stereolabs Windows simulator **sender** DLL. It is separate from the SDK receiver DLL installed above. This branch uses the native IMU ABI from the Stereolabs simulation extension. [Stereolabs simulator extension](https://github.com/stereolabs/zed-isaac-sim)

```powershell
$sender = 'runs/zed_vendor/sender'
$archive = 'runs/zed_vendor/sender.tar.gz'
New-Item -ItemType Directory -Path $sender -Force | Out-Null
Invoke-WebRequest 'https://stereolabs.sfo2.cdn.digitaloceanspaces.com/utils/zed_isaac_sim/sl_zed/5.6.0/sl_zed64_windows_x86_64_5.6.0.tar.gz' -OutFile $archive
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne '0171F7291EDA486BFB06C2B4D2003A220AF6B7AD560AE9A60F7476951D3E8E97') {
    throw 'Unexpected ZED simulator sender checksum'
}
tar -xzf $archive -C $sender sl_zed64.dll
```

## Run

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_gen3_autocross.ps1 -OnnxDevice 0
```

`-OnnxDevice` is the DirectML adapter index. Use the index of the discrete GPU. It was `1` on the reference laptop with Intel integrated graphics. FSDS renders offscreen and closes when the run ends. Add `-ShowWindow` for a 1280 × 720 window. Outputs go under `runs/reproduction`. The launcher checks that the run passes the FSDS acceptance checks and uses `VISUAL INERTIAL` poses in the driving loop.

To repeat the matched v1.2 comparison after the first run finishes, clone the tag to a sibling folder and use the same DirectML device index you used for Gen3.

```powershell
git clone --depth 1 --branch zed2i-ddt-v1.2 https://github.com/zhaosheng1105/FSAI-NTU.git ../FSAI-NTU-v1.2
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_gen3_autocross.ps1 -OnnxDevice 0 -BaselineCheckout ../FSAI-NTU-v1.2
```

The live bridge reprojects FSDS imagery to the stock calibration, submits separately timestamped six-axis IMU data, and receives the frame-matched Gen3 pose over same-machine IPC. It converts camera pose to vehicle pose for the cone-based controller and brakes if tracking becomes unavailable. Area Memory is disabled in the reference run. [Live bridge](scripts/live_zed_fsds.py) · [Virtual camera calibration](configs/zed-sdk-5.6.1-fsds-optics.json)

If the SDK reports `Could not create a new keyframe due to memory limitations`, check Windows **Committed** memory in Task Manager and close other memory-heavy applications before rerunning. The DirectML runtime avoids loading PyTorch into the controller for the matched runs.