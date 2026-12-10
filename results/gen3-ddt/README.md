# Gen3 closed-loop run records

The FSDS evaluator measures finish order, cone hits, lane excursions and stopping distance. Position RMSE compares the SDK and FSDS reference positions from the same starting pose. All recorded control poses come from native Gen3. Simulated Autocross and Trackdrive times cover their timed laps. Skidpad reports the mean of its second and fourth laps.

| Mission | Sensor fusion frames | FSDS stop (m past line) | Evidence |
| --- | ---: | ---: | --- |
| Acceleration | 339/339 | 4.17 | [Summary](acceleration/sequence/summary.json) · [Control frames](acceleration/sequence/closed_loop.csv) · [SDK packets](acceleration/sequence/zed_poses.jsonl) · [Trajectory](acceleration/sequence/trajectory.png) · [Fixture](acceleration/config/) |
| Skidpad | 2227/2227 | 2.88 | [Summary](skidpad/sequence/summary.json) · [Control frames](skidpad/sequence/closed_loop.csv) · [SDK packets](skidpad/sequence/zed_poses.jsonl) · [Trajectory](skidpad/sequence/trajectory.png) · [Fixture](skidpad/config/) |
| Autocross | 648/648 | 4.14 | [Summary](autocross/sequence/summary.json) · [Control frames](autocross/sequence/closed_loop.csv) · [SDK packets](autocross/sequence/zed_poses.jsonl) · [Trajectory](autocross/sequence/trajectory.png) · [Fixture](autocross/config/) |
| Trackdrive | 5027/5028 | 3.83 | [Summary](trackdrive/sequence/summary.json) · [Control frames](trackdrive/sequence/closed_loop.csv) · [SDK packets](trackdrive/sequence/zed_poses.jsonl) · [Trajectory](trackdrive/sequence/trajectory.png) · [Fixture](trackdrive/config/) |
| Autonomous Demonstration | 215/215 | — | [Summary](demonstration/sequence/summary.json) · [Control frames](demonstration/sequence/closed_loop.csv) · [SDK packets](demonstration/sequence/zed_poses.jsonl) · [Trajectory](demonstration/sequence/trajectory.png) · [Fixture](demonstration/config/) |

Use `scripts/verify_run.py` to check an archived mission.

```powershell
.\.venv\Scripts\python.exe scripts/verify_run.py results/gen3-ddt/autocross --mission autocross --require-gen3
```
