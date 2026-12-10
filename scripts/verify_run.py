"""Check result completion and confirm a hardware-equivalent sensor configuration."""

import argparse
import json
from pathlib import Path
import sys


FINISH_COUNTS = {"acceleration": 1, "skidpad": 4, "autocross": 1, "trackdrive": 10}
SKIDPAD_ORDER = ["right", "right", "left", "left"]


def failures(run, mission, require_gen3=False):
    config = json.loads((run / "config/settings.json").read_text(encoding="utf-8"))
    summary = json.loads((run / "sequence/summary.json").read_text(encoding="utf-8"))
    car = next(iter(config["Vehicles"].values()))
    sensors = {name for name, spec in car["Sensors"].items() if spec["Enabled"]}
    checks = {
        "two cameras": len(car["Cameras"]) == 2,
        "only the IMU enabled among non-camera sensors": sensors == {"Imu"},
        "correct mission": summary["event"] == mission,
        f"independent evaluator pass ({summary['end_reason']})": summary["pass_tested_checks"],
        "zero cone hits": summary["cone_hits"] == 0,
        "no frame with vehicle center outside the course": summary["outside_center_frames"] == 0,
        "no conflicting throttle and brake": summary["conflicting_request_frames"] == 0,
    }
    if mission == "demonstration":
        checks["standstill after simulated emergency-brake request"] = (
            summary["final_status"] == "standstill_after_brake_request")
    else:
        checks["independent finish count"] = summary["verified_finish_count"] == FINISH_COUNTS[mission]
        checks["AS Finished"] = summary["simulated_as_finished"]
    if mission == "skidpad":
        if not require_gen3:
            checks["visual map active"] = bool(summary.get("skidpad_visual_map"))
        checks["right-right-left-left at the timing line"] = (
            summary["traverse_order"] == summary["estimated_skidpad_order"] == SKIDPAD_ORDER)
        checks["stationary within 25 m of the finish"] = (
            summary["stopped"] and 0 <= summary["stop_past_line_m"] <= 25)
    if require_gen3:
        sdk = summary.get("zed_gen3", {})
        checks["native Gen3 IMU fusion and matched camera calibration"] = (
            sdk.get("mode") == "GEN_3" and sdk.get("imu_fusion") and sdk.get("calibration_matches_source"))
        checks["VISUAL INERTIAL localization in the driving loop"] = (
            sdk.get("control_fusion_states", {}).get("VISUAL INERTIAL", 0) > 0)
        checks["Gen3 is the sole localizer"] = all(name.startswith('zed_') for name in summary.get('state_counts', {}))
        if mission != "demonstration":
            checks["onboard finish count"] = summary.get("visual_laps") == FINISH_COUNTS[mission]
    for label, pass_check in checks.items():
        if not pass_check:
            yield label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--mission", required=True, choices=[*FINISH_COUNTS, "demonstration"])
    parser.add_argument("--require-gen3", action="store_true")
    opts = parser.parse_args()
    unpassed = list(failures(opts.run, opts.mission, opts.require_gen3))
    if unpassed:
        print(f"FAIL {opts.mission}: {', '.join(unpassed)}", file=sys.stderr)
        return 1
    print(f"PASS {opts.mission}: {opts.run / 'sequence/summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
