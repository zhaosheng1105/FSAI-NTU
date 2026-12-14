# ZED 2i field test on Jetson Xavier

Deploy this branch on a Jetson AGX Xavier or Xavier NX with a physical ZED 2i. The handheld test checks cone detection and stereo range, records the camera trajectory, and draws a forward centerline between the two observed cone rows.

## 1. Check the Jetson system

Use **Ubuntu 20.04 with JetPack 5.1.2 / Jetson Linux (L4T) 35.4.1** for this test. The setup script selects **ZED SDK 5.2.3** for L4T 35.4.x, which supports Gen3 visual-inertial tracking. [NVIDIA JetPack 5.1.2](https://developer.nvidia.com/embedded/jetpack-sdk-512) · [Stereolabs ZED SDK 5.2](https://www.stereolabs.com/developers/release/5.2)

JetPack is NVIDIA's software bundle. It includes Jetson Linux, also called L4T, plus libraries such as CUDA and TensorRT. L4T provides the board's kernel and drivers and uses Ubuntu as its base. Match the ZED SDK installer to the **L4T version on the Jetson**. [NVIDIA Jetson Linux](https://developer.nvidia.com/embedded/jetson-linux-r357) · [Stereolabs platform compatibility](https://docs.stereolabs.com/docs/development/zed-sdk/supported-platforms)

Run these commands on the **Jetson itself**.

```bash
tr -d '\0' </proc/device-tree/model
echo
cat /etc/nv_tegra_release
cat /etc/os-release
```

| L4T on the Xavier | ZED SDK setup | Tracking mode |
| --- | --- | --- |
| 35.4.x | Installs ZED SDK 5.2.3 | Gen3 |
| 35.3.x | Installs ZED SDK 5.0.7 | Gen3 |
| 35.2.x / 35.1.x | Installs ZED SDK 4.2.5 | Gen2 |
| Other 35.x versions | Use an installed ZED SDK or pass a matching Stereolabs installer with `--sdk-installer` | Depends on the SDK |

Xavier's final NVIDIA release is JetPack 5.1.8 / L4T 35.7.0, also based on Ubuntu 20.04. Check for a compatible ZED SDK before using that image for this test. [NVIDIA's final JetPack 5 release for Xavier](https://forums.developer.nvidia.com/t/announcing-end-of-life-for-nvidia-jetpack-5-with-the-release-of-jetpack-5-1-8/387449)

An Ubuntu 24.04 computer can connect to the Jetson over SSH. If Ubuntu 24.04 is running on the Xavier itself, the setup script reports the system version and exits before installing packages.

## 2. Clone and install

On the Jetson, use a regular account with `sudo` access. First-time setup needs internet access and several GB of free storage.

```bash
git clone --depth 1 --branch jetson-xavier-zed2i-field-test https://github.com/zhaosheng1105/FSAI-NTU.git
cd FSAI-NTU
bash setup_jetson.sh --check
bash setup_jetson.sh
```

The setup script installs the system packages, provisions the ZED SDK and Python bindings, downloads and verifies the YOLOv8m cone checkpoint, exports it to ONNX, and runs a model smoke test. It reuses an existing SDK and can be rerun. The Python environment and model live under `runs/jetson/`.

- Supply a matching SDK installer with `bash setup_jetson.sh --sdk-installer /path/to/ZED_SDK.run`. [Stereolabs Jetson installation guide](https://docs.stereolabs.com/docs/development/zed-sdk/linux/work-with-nvidia-jetson/)
- Reuse an existing dynamic YOLOv8 ONNX model with `bash setup_jetson.sh --model /path/to/zawar_fsoco_yolov8m.onnx`.

## 3. Connect the camera and start capture

Connect the ZED 2i directly to a Jetson USB 3 port. Check `lsusb -t` for a link speed of `5000M` or higher. Keep the Jetson online the first time it opens this camera so the SDK can download factory calibration. Close ZED Explorer or Depth Viewer before running the test. [Stereolabs camera setup](https://support.stereolabs.com/articles/7137707731-getting-started-with-your-zed-camera)

```bash
# Check USB capture and camera poses for 15 seconds.
bash run_jetson.sh --pose-only --require-gen3 --seconds 15

# Record a 60-second run over SSH or without a display.
bash run_jetson.sh --require-gen3 --seconds 60

# With a local desktop, show detections and the bird's-eye view. Press q or Esc to stop.
bash run_jetson.sh --require-gen3 --show
```

For a run with Gen2 on ZED SDK 4.2, omit `--require-gen3` and confirm the reported tracking mode in `session.json`.

## 4. Run the handheld checks

1. **Stationary.** Hold the camera still for 5–10 seconds, facing a well-lit area with visible texture. Wait for the valid-pose count to increase. The reported coordinates should stay roughly stable while the camera is still.
2. **Walk out and back.** Mark the initial camera position. Walk straight for about 5 m, pause, then return the camera to the same position and height. Review the direction and scale in `trajectory.png`. The endpoint separation in `summary.json` is a closure error only when the camera physically returns to the same point.
3. **Walk through the cone corridor.** Put 3–4 blue cones on the left and 3–4 yellow cones on the right. Start with a corridor about 3 m wide, with cones 2–3 m apart along each side. Begin roughly 2 m before the first cones. Check the detection boxes and ranges while stationary, then walk slowly with both rows in view. The green line should lie between the rows. Use `--left-color yellow` if the colors are reversed. Cover one row to verify that the line disappears when one side lacks enough usable detections.

## 5. Collect and interpret the results

Each run writes to `runs/jetson/field/<timestamp>/` and prints the exact path in the terminal. From the SSH client, use `scp -r` to copy the run directory.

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
