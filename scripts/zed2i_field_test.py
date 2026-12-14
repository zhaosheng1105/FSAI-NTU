"""Record a handheld ZED 2i test with camera poses, cone ranges and a live centerline."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import json
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np

from common import ROOT
from vision_detection import CONE_COLORS, OnnxConeDetector, draw_boxes


FIELD_WIDTH, FIELD_HEIGHT = 640, 360
MAX_POSE_AGE_NS = 50_000_000


def cone_xyz(depth, box, intrinsics, limits):
    """Use the inner lower portion of the bounding box to sample the cone face."""
    x0, y0, x1, y1 = box.xyxy
    w, h = x1 - x0, y1 - y0
    ia, ib = round(x0 + 0.33 * w), round(x0 + 0.67 * w)
    ja, jb = round(y0 + 0.50 * h), round(y0 + 0.83 * h)
    patch = depth[ja:jb, ia:ib]
    valid = patch[np.isfinite(patch) & (patch >= limits[0]) & (patch <= limits[1])]
    if valid.size < max(4, 0.25 * patch.size):
        return None
    distance = float(np.percentile(valid, 40))
    near = np.abs(valid - distance) <= max(0.15, 0.07 * distance)
    if near.sum() < max(4, valid.size * 0.35):
        return None
    distance = float(np.median(valid[near]))
    fx, fy, cx, cy = intrinsics
    u, v = (x0 + x1) / 2, y0 + 0.67 * h
    return np.array([distance, (cx - u) * distance / fx, (cy - v) * distance / fy])


def pose_basis(quaternion):
    """Return world-from-camera rotation and the level forward/left basis in world XY."""
    x, y, z, w = quaternion / np.linalg.norm(quaternion)
    rotation = np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])
    forward = rotation[:2, 0]
    norm = np.linalg.norm(forward)
    if norm < 0.2:
        return rotation, None
    forward = forward / norm
    return rotation, np.column_stack((forward, [-forward[1], forward[0]]))


def centerline(left, right, width, max_gap, step=0.25):
    """Interpolate between measured boundaries over their shared forward range."""
    if len(left) < 2 or len(right) < 2:
        return []
    left, right = (np.asarray(sorted(points)) for points in (left, right))
    start = max(0.5, left[0, 0], right[0, 0])
    stop = min(left[-1, 0], right[-1, 0])
    if stop - start < 2 * step:
        return []
    samples = np.linspace(start, stop, int(np.ceil((stop - start) / step)) + 1)
    lateral = []
    supported = np.ones(samples.size, dtype=bool)
    for side in (left, right):
        forward, lateral_side = side.T
        # Collapse identical stations, then interpolate only across measured gaps.
        forward, index, counts = np.unique(forward, return_index=True, return_counts=True)
        if len(forward) < 2:
            return []
        lateral_side = np.add.reduceat(lateral_side, index) / counts
        lateral.append(np.interp(samples, forward, lateral_side))
        next_index = np.clip(np.searchsorted(forward, samples), 1, len(forward) - 1)
        supported &= forward[next_index] - forward[next_index - 1] <= max_gap
    left_y, right_y = lateral
    supported &= (left_y - right_y >= width[0]) & (left_y - right_y <= width[1])
    indices = np.flatnonzero(supported)
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    segment = next((group for group in groups if group.size >= 3), None)
    if segment is None:
        return []
    return np.column_stack((samples[segment], (left_y + right_y)[segment] / 2)).tolist()


def render(image, boxes, points, line, status, max_range):
    draw_boxes(image, boxes)
    panel = np.full((FIELD_HEIGHT, 340, 3), (32, 32, 32), np.uint8)
    origin = np.array([panel.shape[1] // 2, FIELD_HEIGHT - 28])
    scale = min(19, (FIELD_HEIGHT - 65) / max_range)

    def pixel(point):
        fwd, left = point
        return tuple(np.rint(origin - [left * scale, fwd * scale]).astype(int))

    for meters in range(2, int(max_range) + 1, 2):
        y = pixel((meters, 0))[1]
        cv2.line(panel, (18, y), (320, y), (70, 70, 70), 1)
        cv2.putText(panel, f'{meters} m', (18, y - 3), 0, 0.42, (190, 190, 190), 1)
    cv2.line(panel, pixel((0, 0)), pixel((max_range, 0)), (85, 85, 85), 1)
    cv2.circle(panel, pixel((0, 0)), 5, (240, 240, 240), -1)
    for label, point in points:
        cv2.circle(panel, pixel(point), 5, CONE_COLORS[label], -1, cv2.LINE_AA)
    if line:
        cv2.polylines(panel, [np.array([pixel(point) for point in line], np.int32)], False,
                      (100, 255, 85), 2, cv2.LINE_AA)
    cv2.putText(panel, 'Front (level) | left / right', (16, 23), 0, 0.52, (240, 240, 240), 1)
    cv2.putText(panel, 'Centerline' if line else 'No supported centerline', (16, 352), 0,
                0.48, (100, 255, 85) if line else (190, 190, 190), 1)
    cv2.rectangle(image, (0, 0), (FIELD_WIDTH, 26), (32, 32, 32), -1)
    cv2.putText(image, status, (8, 18), 0, 0.48, (245, 245, 245), 1)
    return np.hstack((image, panel))


def analyze(snapshot, detector, intrinsics, args):
    timestamp, image, depth, position, orientation, state = snapshot
    boxes, elapsed = detector(image)
    position_ok = position is not None
    rotation, basis = pose_basis(orientation) if position_ok else (None, None)
    cones, points = [], []
    for box in boxes:
        xyz = cone_xyz(depth, box, intrinsics, args.range)
        cone = {'label': box.label, 'score': box.score, 'box_xyxy_px': list(map(float, box.xyxy)),
                'xyz_camera_m': None, 'forward_left_m': None, 'xyz_world_m': None}
        if xyz is not None:
            cone['xyz_camera_m'] = xyz.tolist()
            box.position = (xyz[0], -xyz[1])
            if position_ok:
                relative_world = rotation @ xyz
                cone['xyz_world_m'] = (position + relative_world).tolist()
                if basis is not None:
                    point = (relative_world[:2] @ basis).tolist()
                    cone['forward_left_m'] = point
                    points.append((box.label, point))
        cones.append(cone)
    right_color = 'yellow' if args.left_color == 'blue' else 'blue'
    left = [point for color, point in points if color == args.left_color]
    right = [point for color, point in points if color == right_color]
    line = centerline(left, right, args.width, args.max_gap)
    line_world = (np.asarray(line) @ basis.T + position[:2]).tolist() if line else []
    status = f'Tracking {state} | {elapsed:.0f} ms inference | {len(left)} left / {len(right)} right'
    preview = render(image, boxes, points, line, status, args.range[1])
    return preview, {'timestamp_ns': timestamp, 'tracking_state': state,
                     'inference_ms': round(elapsed, 1), 'cones': cones,
                     'centerline_forward_left_m': line, 'centerline_world_xy_m': line_world}


def inspect_model(args):
    detector = OnnxConeDetector(args.model, args.conf, args.imgsz, threads=args.threads)
    if not {'blue', 'yellow'}.issubset(detector.names.values()):
        raise RuntimeError(f'Model must expose blue and yellow cone classes: {detector.names}')
    if args.check_model:
        _, elapsed = detector(np.full((FIELD_HEIGHT, FIELD_WIDTH, 3), 114, np.uint8))
        print(f'Model OK ({elapsed:.0f} ms CPU warm-up): {detector.names}')
    return detector


def save_trajectory(path, positions):
    if not positions:
        return
    xy = np.asarray(positions)[:, :2]
    # World +X points up and +Y points left, with equal scale on both axes.
    pixels = -xy[:, ::-1]
    midpoint = (pixels.min(axis=0) + pixels.max(axis=0)) / 2
    scale = 390 / max(1.0, np.ptp(pixels, axis=0).max())
    pixels = np.rint((pixels - midpoint) * scale + 240).astype(np.int32)
    plot = np.full((480, 480, 3), 32, np.uint8)
    cv2.polylines(plot, [pixels], False, (228, 228, 228), 2, cv2.LINE_AA)
    cv2.circle(plot, tuple(pixels[0]), 7, (255, 180, 70), -1)
    cv2.circle(plot, tuple(pixels[-1]), 4, (85, 255, 100), -1)
    length = round(min(scale, 90))
    cv2.line(plot, (24, 448), (24 + length, 448), (228, 228, 228), 2)
    cv2.putText(plot, f'{length / scale:.2f} m', (24, 470), 0, 0.45, (228, 228, 228), 1)
    cv2.putText(plot, 'World XY | blue start, green end', (15, 24), 0, 0.52, (240, 240, 240), 1)
    cv2.imwrite(str(path), plot)


def capture(camera, sl, info, resolution, tracking, detector, run_dir, args):
    image, depth, pose = sl.Mat(), sl.Mat(), sl.Pose()
    runtime = sl.RuntimeParameters()
    runtime.enable_depth = detector is not None
    runtime.confidence_threshold = 80
    intrinsics = (info.fx, info.fy, info.cx, info.cy)
    summary = {'tracking_mode': tracking.name, 'frames': 0, 'valid_pose_frames': 0,
               'detection_frames': 0, 'centerline_frames': 0}
    positions = []
    previous_frame = None
    start = monotonic()
    last_grab, next_report, next_preview = start, start, start
    pending = None
    with (run_dir / 'trajectory.csv').open('w', newline='', encoding='utf-8') as poses, \
            (run_dir / 'detections.jsonl').open('w', encoding='utf-8') as detections, \
            ThreadPoolExecutor(max_workers=1) as pool:
        rows = csv.writer(poses)
        rows.writerow(['image_timestamp_ns', 'pose_timestamp_ns', 'state', 'fusion', 'valid',
                       'pose_confidence', 'x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw'])

        def save_result(result):
            nonlocal next_preview
            preview, record = result
            detections.write(json.dumps(record, allow_nan=False) + '\n')
            summary['detection_frames'] += 1
            summary['centerline_frames'] += bool(record['centerline_forward_left_m'])
            if monotonic() >= next_preview:
                temporary = run_dir / 'latest.part.jpg'
                if cv2.imwrite(str(temporary), preview):
                    temporary.replace(run_dir / 'latest.jpg')
                next_preview = monotonic() + 1
            if args.show:
                cv2.imshow('ZED 2i field test', preview)

        try:
            while not args.seconds or monotonic() - start < args.seconds:
                if pending is not None and pending.done():
                    save_result(pending.result())
                    pending = None
                if args.show and (cv2.waitKey(1) & 0xff) in (27, ord('q')):
                    break
                result = camera.grab(runtime)
                now = monotonic()
                if result != sl.ERROR_CODE.SUCCESS:
                    if now - last_grab >= 8:
                        raise RuntimeError(f'No camera frames for 8 seconds: {result}')
                    sleep(0.01)
                    continue
                timestamp = camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
                if timestamp == previous_frame:
                    if now - last_grab >= 8:
                        raise RuntimeError('Camera timestamps stopped advancing for 8 seconds.')
                    continue
                previous_frame, last_grab = timestamp, now
                state = camera.get_position(pose, sl.REFERENCE_FRAME.WORLD)
                pose_timestamp = pose.timestamp.get_nanoseconds()
                position = np.array(pose.get_translation().get(), dtype=float)
                orientation = np.array(pose.get_orientation().get(), dtype=float)
                # Older SDKs expose only the tracking state.
                status = getattr(camera, 'get_positional_tracking_status', None)
                fusion = str(getattr(status(), 'tracking_fusion_status', '')) if status is not None else ''
                valid = (state == sl.POSITIONAL_TRACKING_STATE.OK and pose_timestamp > 0
                         and abs(timestamp - pose_timestamp) <= MAX_POSE_AGE_NS
                         and np.isfinite(position).all() and np.isfinite(orientation).all()
                         and np.linalg.norm(orientation) > 0.5)
                coordinates = [*position, *orientation] if valid else [''] * 7
                rows.writerow([timestamp, pose_timestamp, str(state), fusion, int(valid),
                               pose.pose_confidence, *coordinates])
                summary['frames'] += 1
                summary['valid_pose_frames'] += bool(valid)
                if valid:
                    positions.append(position)
                if detector is not None and pending is None:
                    image_status = camera.retrieve_image(image, sl.VIEW.LEFT, sl.MEM.CPU, resolution)
                    depth_status = camera.retrieve_measure(depth, sl.MEASURE.DEPTH, sl.MEM.CPU, resolution)
                    if image_status == depth_status == sl.ERROR_CODE.SUCCESS:
                        bgr = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)
                        snapshot = (timestamp, bgr, depth.get_data().copy(), position if valid else None,
                                    orientation if valid else None, str(state))
                        pending = pool.submit(analyze, snapshot, detector, intrinsics, args)
                if now >= next_report:
                    poses.flush()
                    detections.flush()
                    xyz = ' '.join(f'{value:+.2f}' for value in position) + ' m' if valid else 'unavailable'
                    print(f'{now - start:.1f}s | {state} {fusion} | valid pose '
                          f'{summary["valid_pose_frames"]}/{summary["frames"]} | XYZ {xyz} | '
                          f'centerline {summary["centerline_frames"]}/{summary["detection_frames"]}')
                    next_report = now + 2
        except KeyboardInterrupt:
            print('Stopping capture.')
        finally:
            try:
                if pending is not None:
                    save_result(pending.result())
            finally:
                summary['duration_s'] = round(monotonic() - start, 2)
                summary['endpoint_displacement_xy_m'] = (
                    float(np.linalg.norm(positions[-1][:2] - positions[0][:2])) if len(positions) >= 2 else None)
                (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
                save_trajectory(run_dir / 'trajectory.png', positions)
                print(f'Logs: {run_dir}')
    return summary


def run(args):
    import pyzed.sl as sl

    detector = None if args.pose_only else inspect_model(args)
    cv2.setNumThreads(1)
    camera = sl.Camera()
    init = sl.InitParameters()
    init.camera_resolution = sl.RESOLUTION.HD720
    init.camera_fps = 30
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Z_UP_X_FWD
    init.coordinate_units = sl.UNIT.METER
    init.depth_mode = sl.DEPTH_MODE.NONE if args.pose_only else sl.DEPTH_MODE.PERFORMANCE
    init.depth_minimum_distance = args.range[0]
    init.depth_maximum_distance = args.range[1]
    init.open_timeout_sec = 10
    result = camera.open(init)
    if result != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f'ZED open failed: {result}. Check USB 3, power and ZED Diagnostic.')
    try:
        resolution = sl.Resolution(FIELD_WIDTH, FIELD_HEIGHT)
        info = camera.get_camera_information(resolution)
        if info.camera_model != sl.MODEL.ZED2i:
            raise RuntimeError(f'Expected a ZED 2i, connected camera reports {info.camera_model}.')
        tracking = sl.PositionalTrackingParameters()
        modes = sl.POSITIONAL_TRACKING_MODE
        tracking.mode = getattr(modes, 'GEN_3', modes.GEN_2)
        if args.require_gen3 and tracking.mode != getattr(modes, 'GEN_3', None):
            raise RuntimeError('GEN_3 is unavailable. Use the ZED SDK 5.2 setup in the README.')
        tracking.enable_imu_fusion = True
        tracking.enable_area_memory = False
        tracking.enable_pose_smoothing = False
        tracking.set_gravity_as_origin = True
        result = camera.enable_positional_tracking(tracking)
        if result != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f'Enabling {tracking.mode} tracking failed: {result}')
        date = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        run_dir = args.output / date
        run_dir.mkdir(parents=True)
        calibration = info.camera_configuration.calibration_parameters.left_cam
        metadata = {'serial_number': info.serial_number, 'sdk': sl.Camera.get_sdk_version(),
                    'tracking_mode': tracking.mode.name, 'left_color': args.left_color,
                    'depth_range_m': args.range, 'centerline_width_m': args.width,
                    'centerline_max_gap_m': args.max_gap, 'pose_only': args.pose_only,
                    'detector_confidence': args.conf, 'detector_imgsz': args.imgsz,
                    'camera_fps_requested': init.camera_fps, 'processing_resolution': [FIELD_WIDTH, FIELD_HEIGHT]}
        (run_dir / 'session.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        print(f'ZED 2i #{info.serial_number} | SDK {metadata["sdk"]} | {tracking.mode.name} | hold still while tracking initializes')
        summary = capture(camera, sl, calibration, resolution, tracking.mode, detector, run_dir, args)
        if not summary['valid_pose_frames']:
            raise RuntimeError('No usable camera poses recorded. Check tracking state and pose timestamps in trajectory.csv.')
        if detector is not None and not summary['detection_frames']:
            raise RuntimeError('No RGB/depth pairs were processed. Check the USB link and the SDK depth viewer.')
    finally:
        camera.close()
        if args.show:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT / 'runs/jetson/zawar_fsoco_yolov8m.onnx')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/jetson/field')
    parser.add_argument('--seconds', type=float, default=0, help='0 runs until Ctrl+C or q')
    parser.add_argument('--show', action='store_true', help='show a local desktop window')
    parser.add_argument('--pose-only', action='store_true', help='check camera and tracking without YOLO or depth')
    parser.add_argument('--check-model', action='store_true', help='smoke-test ONNX without a camera')
    parser.add_argument('--require-gen3', action='store_true')
    parser.add_argument('--left-color', choices=('blue', 'yellow'), default='blue')
    parser.add_argument('--range', type=float, nargs=2, metavar=('MIN_M', 'MAX_M'), default=(0.7, 12.0))
    parser.add_argument('--width', type=float, nargs=2, metavar=('MIN_M', 'MAX_M'), default=(1.4, 6.0))
    parser.add_argument('--max-gap', type=float, default=5.0, help='largest forward gap interpolated, in meters')
    parser.add_argument('--imgsz', type=int, default=384)
    parser.add_argument('--conf', type=float, default=0.30)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if (not 0 <= args.seconds < float('inf') or args.threads < 1 or not 0 < args.conf < 1
            or args.imgsz < 128 or args.imgsz % 32 or not 0 < args.max_gap < float('inf')
            or not 0 < args.range[0] < args.range[1] < float('inf')
            or not 0 < args.width[0] < args.width[1] < float('inf')):
        parser.error('Check duration, thread count, confidence, input size (multiple of 32), range, width and gap.')
    if args.show and args.pose_only:
        parser.error('--pose-only writes CSV and terminal status. Run without it for the preview.')
    if args.show:
        import os
        if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            parser.error('--show requires a desktop display. Leave it off for an SSH session.')
    try:
        if args.check_model:
            inspect_model(args)
        else:
            run(args)
    except (ImportError, RuntimeError, OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
