# Autocross repeatability on Windows

Five sequential closed-loop runs used Gen3 5.6.1, the same FSDS fixture, 960 × 540 stereo at a requested 12 Hz, 400 Hz IMU polling, the same FP32 YOLOv8m DirectML backend, a 3.2 m/s target and the same per-process Windows scheduling hints. Host readings were sampled every two seconds. The simulator and controller restarted between runs.

| Trial | Mean control rate (Hz) | P95 frame interval (ms) | Minimum Windows commit headroom (GiB) | SDK keyframe memory errors | FSDS outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 11.80 | 91.48 | 2.68 | 0 | Passed |
| 2 | 11.16 | 108.54 | 1.85 | 46 | Out of bounds |
| 3 | 11.69 | 97.92 | 1.91 | 139 | Out of bounds |
| 4 | 11.63 | 97.43 | 1.79 | 142 | Out of bounds |
| 5 | 11.69 | 96.94 | 2.10 | 139 | Passed with 12.15 m XY RMSE |

No run had a control frame interval above 200 ms or a two-second window below 8 Hz. Four runs logged the SDK message that it could not create keyframes because of memory limitations. These runs used inertial-only pose updates for part of the run. The clean run used `VISUAL INERTIAL` on all 651 frames, with 0.06 m XY RMSE. The other completed run illustrates why an FSDS finish and a usable global pose need separate checks.

The association between lower commit headroom and SDK keyframe failures was observed on this machine. These measurements do not isolate the contribution of individual background processes. The 350 ms inertial-only stop was added after the five same-configuration runs.

[Machine-readable measurements](autocross-repeat.json)
