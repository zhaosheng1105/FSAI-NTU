# ZED 2i field test on Jetson Xavier

Deploy this branch on a Jetson AGX Xavier or Xavier NX with a physical ZED 2i. The handheld test checks cone detection and stereo range, records the camera trajectory, and draws a forward centerline between the two observed cone rows.

## On-site command checklist

Run each block in order in the **same terminal on the Xavier**. Use a regular account with `sudo` access. The first installation needs internet access and several GB of free storage.

### 1. Check the board and its system

Use **Ubuntu 20.04 with JetPack 5.1.2 / Jetson Linux (L4T) 35.4.1** for this test. The setup script selects **ZED SDK 5.2.3** for L4T 35.4.x, which supports Gen3 visual-inertial tracking. [NVIDIA JetPack 5.1.2](https://developer.nvidia.com/embedded/jetpack-sdk-512) · [Stereolabs ZED SDK 5.2](https://www.stereolabs.com/developers/release/5.2)

```bash
uname -m
tr -d '\0' </proc/device-tree/model
echo
head -n 1 /etc/nv_tegra_release
grep '^VERSION_ID=' /etc/os-release
```

The recommended image reports `aarch64`, a board name containing `Xavier`, `R35 (release), REVISION: 4.1` and `VERSION_ID="20.04"`. If your versions differ, check [system and SDK compatibility](#system-and-sdk-compatibility) before installing.

### 2. Clone the field-test branch

```bash
if ! command -v git >/dev/null 2>&1; then
    sudo apt-get update && sudo apt-get install -y git
fi
git clone --depth 1 --branch jetson-xavier-zed2i-field-test https://github.com/zhaosheng1105/FSAI-NTU.git FSAI-NTU &&
    cd FSAI-NTU &&
    git branch --show-current
```

The last line should be `jetson-xavier-zed2i-field-test`. If you already have a checkout on that branch, open it and use `git pull --ff-only` to update it.

### 3. Install the environment

```bash
bash setup_jetson.sh --check &&
    bash setup_jetson.sh
```

The preflight prints the board, Ubuntu and L4T versions. On the recommended image, a fresh installation prints `ZED SDK 5.2.3`. Look for `Model OK` and `Setup complete` at the end. The setup script installs system packages, checks or installs the ZED SDK, verifies the cone checkpoint and runs a smoke test on the exported ONNX model. It can be rerun and reuses an installed SDK. The environment and model are saved under `runs/jetson/`.

### 4. Connect the ZED 2i and check the USB link

Plug the camera directly into a Jetson USB 3 port. Keep the Jetson online for the first camera open so the SDK can download factory calibration. Close ZED Explorer or Depth Viewer before capture. [Stereolabs camera setup](https://support.stereolabs.com/articles/7137707731-getting-started-with-your-zed-camera)

```bash
lsusb -d 2b03:
lsusb -t
```

The first command should list a Stereolabs device. Match its bus and device number in the USB tree and check that the camera is linked at `5000M` or faster. If it appears at `480M`, check the port and cable before starting capture.

### 5. Run the 15-second pose check

Hold the camera still and point it at a well-lit, textured area. Keep it still while tracking initializes.

```bash
bash run_jetson.sh --pose-only --require-gen3 --seconds 15
```

The terminal should show the **ZED 2i serial number**, `GEN_3` and a rising `valid pose` count. While the camera is still, the reported XYZ coordinates should remain roughly stable. The command prints a `Logs:` path containing `trajectory.csv` and `trajectory.png`. Continue when valid poses are being recorded.

### 6. Run the first cone and centerline test

Lay out 3–4 blue cones on the left and 3–4 yellow cones on the right, about **3 m** between rows and **2–3 m** between cones on each side. Start roughly **2 m** before the first cones. Wait for valid poses, then walk slowly forward with both rows in view.

Over SSH or without a display, run this command.

```bash
bash run_jetson.sh --require-gen3 --seconds 60
```

For a live preview on the Xavier desktop, run this command instead. Press `q` or Esc to stop early.

```bash
bash run_jetson.sh --require-gen3 --seconds 60 --show
```

The live preview or saved `latest.jpg` should show detection boxes and ranges, plus a green centerline between the rows when both sides have enough depth-valid detections. The terminal reports the centerline frame count. Use `--left-color yellow` if the colors are reversed.

### 7. Inspect the first full run

```bash
run_dir="$(find runs/jetson/field -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)"
printf 'Run directory: %s\n' "$run_dir"
test -n "$run_dir" && cat "$run_dir/summary.json" && ls -1 "$run_dir"
```

Check that `valid_pose_frames` and `detection_frames` are above zero. When both cone rows were in view, look for `centerline_frames` above zero and inspect `latest.jpg` for the line between the rows. The terminal prints the run directory at exit. See [Troubleshooting](#troubleshooting) if the line stays absent.

## System and SDK compatibility

JetPack is NVIDIA's software bundle. It includes Jetson Linux, also called L4T, plus libraries such as CUDA and TensorRT. L4T provides the board's kernel and drivers and uses Ubuntu as its base. Match the ZED SDK installer to the **L4T version on the Jetson**. [NVIDIA Jetson Linux](https://developer.nvidia.com/embedded/jetson-linux-r357) · [Stereolabs platform compatibility](https://docs.stereolabs.com/docs/development/zed-sdk/supported-platforms)

| L4T on the Xavier | ZED SDK setup | Tracking mode |
| --- | --- | --- |
| 35.4.x | Installs ZED SDK 5.2.3 | Gen3 |
| 35.3.x | Installs ZED SDK 5.0.7 | Gen3 |
| 35.2.x / 35.1.x | Installs ZED SDK 4.2.5 | Gen2 |
| Other 35.x versions | Use an installed ZED SDK or supply a matching installer | Depends on the SDK |

Xavier's final NVIDIA release is JetPack 5.1.8 / L4T 35.7.0, also based on Ubuntu 20.04. Check for a compatible ZED SDK before using that image for this test. [NVIDIA's final JetPack 5 release for Xavier](https://forums.developer.nvidia.com/t/announcing-end-of-life-for-nvidia-jetpack-5-with-the-release-of-jetpack-5-1-8/387449)

An Ubuntu 24.04 computer can connect to the Jetson over SSH. If Ubuntu 24.04 is running on the Xavier itself, the setup script reports the system version and exits before installing packages.

- Supply a matching SDK installer with `bash setup_jetson.sh --sdk-installer /path/to/ZED_SDK.run`. [Stereolabs Jetson installation guide](https://docs.stereolabs.com/docs/development/zed-sdk/linux/work-with-nvidia-jetson/)
- Reuse an existing dynamic YOLOv8 ONNX model with `bash setup_jetson.sh --model /path/to/zawar_fsoco_yolov8m.onnx`.
- For a run with Gen2 on ZED SDK 4.2, omit `--require-gen3` and confirm the reported tracking mode in `session.json`.

## Review the trajectory and logs

Each run writes to `runs/jetson/field/<timestamp>/` and prints the exact path in the terminal. From the SSH client, use `scp -r` to copy the run directory.

For an out-and-back check, mark the starting point, walk straight for about 5 m, pause, then return the camera to the same position and height. Review the direction and scale in `trajectory.png`. The endpoint separation in `summary.json` is a closure error only when the camera physically returns to the same point. To check the centerline's response to missing detections, cover one cone row and confirm that the line disappears.

| File | Contents |
| --- | --- |
| `latest.jpg` | Latest saved camera overlay and bird's-eye view, updated about once a second during full runs |
| `trajectory.csv` | Image and pose timestamps, tracking state, valid-pose flag, world position and orientation. Invalid poses have blank coordinates |
| `trajectory.png` | World XY trajectory with the start, end and scale marked |
| `detections.jsonl` | Per-inference-frame boxes, scores, cone coordinates and centerline. Missing depth is `null` and a missing centerline is `[]` |
| `summary.json` and `session.json` | Frame counts, horizontal endpoint separation, hardware and run settings |

Camera coordinates are in meters with axes forward, left and up. The world frame is gravity-aligned and starts near the camera's initial position. The centerline uses cones from the same image and covers only the forward range observed on both sides. It needs at least two depth-valid cones of each boundary color, a corridor width of 1.4–6 m by default and gaps no greater than 5 m between observations used for interpolation. Orange cones are logged separately from the boundary colors.

## Troubleshooting

- **Camera fails to open.** Check USB link speed and Jetson power, then use ZED Diagnostic to verify the connection. Close the diagnostic tool before retrying.
- **Poses appear but the centerline stays empty.** Check `latest.jpg` and `detections.jsonl` for two cones with usable depth on each side. Verify the color order, spacing, camera tilt and lighting.
- **Detection is slow or misses distant cones.** YOLO runs on the CPU with ONNX Runtime while the ZED SDK continues camera capture, so pose and inference frame counts may differ. Try `--imgsz 320` for lower inference latency or `--imgsz 480` for small or distant cones.
