# FS-AI DDT 2027 simulation coverage

The Windows simulation covers the four scored DDT driving events and the motion sequence of the Autonomous Demonstration. It uses the FS-AI rules published on 18 November 2026. [Official FS-AI 2027 rules](https://imeche-formula-student-2027.eventsairsite.com/rules)

| Event | FS-AI clauses | What the simulator checks |
| --- | --- | --- |
| Acceleration | D5.1, D5.3 | Stage the nose 0.30 m before the line, time a 75 m run, stop in the lane within 100 m and reach the simulated AS Finished state. |
| Skidpad | D4.1, D4.3, D4.4 | Stage the nose 15 m before the line, complete right–right–left–left, time the second and fourth laps, exit forward and stop within 25 m. |
| Autocross / Sprint | D6.1, D6.3 | Stage the front axle 6 m before the line, time one lap, stop within 30 m and reach simulated AS Finished. |
| Trackdrive | D8.1, D8.2, D8.4 | Stage the front axle 6 m before the line, count and time ten laps and stop within 30 m. |
| Autonomous Demonstration | IN2.3 | Verify the left-right-center steering requests, first drive and standstill, second drive, simulated emergency brake request and subsequent standstill. |

[Current Gen3 run evidence](../results/gen3-ddt/README.md) · [Independent observer and fixtures](../scripts/ddt_course.py) · [Acceptance checks](../scripts/verify_run.py)

## Controller inputs and safety boundaries

- Each FSDS run creates new localization, perception and lap-counter state. Gen3 starts with Area Memory disabled. Skidpad generates its path from published dimensions and current gate observations. Other driving events use the cone lane and timing gates observed during the run.
- The controller sees the simulated stereo and raw IMU. The independent observer uses simulator truth at image acquisition time to calculate timing and record the outcome. Its protective out-of-bounds stop can veto the command.
- The archive records the simulator referee's cone hits and vehicle reference-point excursions. Real D9 penalties depend on the event and the official wheel and cone-base geometry.

## Physical ADS-DV integration

The race application in this repository runs on FSDS. The actual vehicle must satisfy T1, T4 and IN2, including ADS-DV mounting and sensor approval, the VCU CAN handshake, AMI selection, RES start, independent EBS actuation, and Static Inspection A/B. The virtual brake and AS Finished transitions in the demonstration exercise the application sequence in FSDS. Any physical deployment must also verify the actual ZED 2i mounting, time synchronization, performance and loss-of-tracking behavior on the vehicle.