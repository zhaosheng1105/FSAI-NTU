# Online Autocross comparison

[Trajectories and error plot](comparison.png) · [Machine-readable comparison](comparison.json)

| Run | SDK and detector | Evidence |
| --- | --- | --- |
| Gen3 | ZED SDK 5.6.1 Gen3, stock virtual calibration, native IMU, Area Memory off, FP32 DirectML | [Summary](gen3/sequence/summary.json) · [Control frames](gen3/sequence/closed_loop.csv) · [SDK packets](gen3/sequence/zed_poses.jsonl) · [Configuration](gen3/config/) |
| v1.2 matched | Tagged localization and control, same FP32 DirectML detector as Gen3 | [Summary](v1.2-matched/sequence/summary.json) · [Control frames](v1.2-matched/sequence/closed_loop.csv) · [Configuration](v1.2-matched/config/) |
| v1.2 default | Tagged localization, control and default PyTorch detector | [Summary](v1.2-default/sequence/summary.json) · [Control frames](v1.2-default/sequence/closed_loop.csv) · [Configuration](v1.2-default/config/) |

The two baseline runs used `zed2i-ddt-v1.2` at commit `640d06a037fa2d81029233b37067f269b39383bf`. The primary comparison used a 3.2 m/s target speed, a 12 Hz stereo request rate, 960 × 540 captures, and 640-pixel disparity and detector inputs. DirectML used adapter 1, the RTX 4060 Laptop GPU on the test machine. Both DirectML runs used the same ONNX export, whose SHA-256 was `47e1701dc479ff8e1fc680a3f5c070820439e2132127f935a725c0b0ff7db68c`. The Gen3 run requested 400 Hz raw IMU polling. The v1.2 runs used the tag default of 100 Hz. The summaries record the actual unique sample rates.

The control logs preserve the SDK or v1.2 pose, FSDS reference pose and control commands for each frame. `zed_poses.jsonl` includes receiver initialization and parked warm-up packets as well as lap data. Use `zed_gen3.control_fusion_states` in the Gen3 summary for the fusion status of the frames that used a pose in the loop. Each run includes the actual camera and course fixture used to score it.

From the repository root, validate the archived runs with the existing checker.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python scripts/verify_run.py results/autocross-gen3/gen3 --mission autocross --require-gen3
& $python scripts/verify_run.py results/autocross-gen3/v1.2-matched --mission autocross
& $python scripts/verify_run.py results/autocross-gen3/v1.2-default --mission autocross
```