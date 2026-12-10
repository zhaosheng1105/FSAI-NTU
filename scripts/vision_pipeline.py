"""Compare cone detectors and replay a synchronized RGB sequence on Windows."""

import argparse
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from common import ROOT
from vision_detection import Box, BoxScore, Detector, cone_label, draw_boxes, read_bgr
from vision_geometry import Camera, ConeMap, Stereo, VisualOdometry, cone_position, pose_xy, transform_xy


LOCAL_WEIGHTS = ROOT / 'runs/train/cone_yolo11n/weights/best.pt'


def stats(values):
    if not values:
        return None
    data = np.asarray(values)
    return {'median': float(np.median(data)), 'p95': float(np.percentile(data, 95))}


def dataset_truth(path, width, height, labels, merge_orange):
    truth = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        index, cx, cy, w, h = line.split()
        label = labels[int(index)]
        if merge_orange and label == 'large_orange':
            label = 'orange'
        if label is not None:
            cx, cy, w, h = map(float, (cx, cy, w, h))
            truth.append(Box(label, ((cx-w/2)*width, (cy-h/2)*height, (cx+w/2)*width, (cy+h/2)*height)))
    return truth


def benchmark(args, detector):
    from yaml import safe_load
    names = safe_load(args.data_yaml.read_text(encoding='utf-8'))['names']
    labels = {int(i): cone_label(name) for i, name in (names.items() if isinstance(names, dict) else enumerate(names))}
    images = sorted(p for p in (args.split / 'images').iterdir()
                    if p.suffix.lower() in ('.png', '.jpeg', '.jpg', '.bmp'))
    if not images:
        raise ValueError(f'No images found in {args.split / "images"}')
    score = BoxScore()
    timings = []
    for index, path in enumerate(images[:args.max_frames], 1):
        image = read_bgr(path)
        height, width = image.shape[:2]
        truth = dataset_truth(args.split / 'labels' / (path.stem + '.txt'), width, height, labels, args.merge_orange)
        boxes, ms = detector(image)
        score.update(boxes, truth)
        if index > 1:
            timings.append(ms)
    return {'input': str(args.split), 'mode': 'benchmark', 'detection': score.summary(),
            'detector_ms_after_warmup': stats(timings), 'detector_device': detector.device}


def load_truth(sequence, merge_orange):
    path = sequence / 'evaluation/cones.jsonl'
    if not path.exists():
        return {}
    truth = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            frame = json.loads(line)
            boxes = []
            for cone in frame['cones']:
                label = cone['label']
                if merge_orange and label == 'large_orange':
                    label = 'orange'
                boxes.append(Box(label, tuple(cone['xyxy']), position=tuple(cone['position'])))
            truth[frame['frame']] = boxes
    return truth


def odometry_summary(poses, frame_count):
    valid = [row for row in poses if row[2] is not None]
    result = {'tracked_frames': len(valid), 'frames': frame_count, 'coverage': len(valid) / frame_count}
    paired = [(estimate, truth) for _, _, estimate, truth in valid if truth is not None]
    if paired:
        offsets = np.asarray([np.linalg.inv(truth) @ estimate for estimate, truth in paired])
        heading = np.rad2deg(np.arctan2(offsets[:, 1, 0], offsets[:, 0, 0]))
        squared_xy = np.sum(offsets[:, :2, 2] ** 2, axis=1)
        result.update(gt_matched_frames=len(paired), position_rmse_m=float(np.sqrt(np.mean(squared_xy))),
                      lateral_rmse_m=float(np.sqrt(np.mean(offsets[:, 1, 2] ** 2))),
                      heading_rmse_deg=float(np.sqrt(np.mean(heading ** 2))),
                      last_tracked_position_error_m=float(np.sqrt(squared_xy[-1])))
    return result


def draw_trajectories(path, poses):
    colors = {'truth': (40, 40, 40), 'stereo': (205, 92, 30), 'mono': (30, 95, 183),
              'stereo + loop': (60, 130, 45), 'stereo + cones': (130, 35, 135),
              'stereo + imu': (35, 120, 140), 'stereo + imu + lidar': (118, 55, 170),
              'stereo + loop + lidar': (118, 55, 170)}
    names = {'truth': 'Ground truth', 'stereo': 'Stereo VO', 'mono': 'Mono VO',
             'stereo + cones': 'With cones', 'stereo + loop': 'With cones + loop',
             'stereo + imu': 'Stereo + IMU', 'stereo + imu + lidar': 'Stereo + IMU + LiDAR',
             'stereo + loop + lidar': 'Stereo + LiDAR'}
    series = [(key, [None if row[2] is None else row[2][:2, 2] for row in rows])
              for key, rows in poses.items()]
    truth = [None if row[3] is None else row[3][:2, 2] for row in next(iter(poses.values()))]
    series.insert(0, ('truth', truth))
    points = np.array([point for _, values in series for point in values if point is not None])
    lower, upper = points.min(axis=0), points.max(axis=0)
    scale = min(640 / max(1, upper[0] - lower[0]), 410 / max(1, upper[1] - lower[1]))
    canvas = np.full((520, 740, 3), 250, np.uint8)
    for i, (label, values) in enumerate(series):
        color = colors.get(label, (38, 123, 203))
        cv2.putText(canvas, names.get(label, label), (48 + 165 * i, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 1, cv2.LINE_AA)
        previous = None
        for point in values:
            current = None if point is None else tuple(
                np.rint((point - lower) * [scale, -scale] + [48, 470]).astype(int))
            if previous is not None and current is not None:
                cv2.line(canvas, previous, current, color, 2, cv2.LINE_AA)
            previous = current
    scale_bar = 5 if scale <= 34 else 1 if scale <= 170 else 0.25
    cv2.putText(canvas, f'{scale_bar:g} m', (485, 505), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (73, 73, 73), 1, cv2.LINE_AA)
    cv2.line(canvas, (535, 500), (535 + round(scale_bar * scale), 500), (73, 73, 73), 2)
    cv2.imencode('.png', canvas)[1].tofile(path)


def replay(args, detector):
    sequence = args.sequence
    metadata = json.loads((sequence / 'sequence.json').read_text(encoding='utf-8'))
    camera = Camera(**metadata['camera'])
    with (sequence / 'frames.csv').open(newline='', encoding='utf-8') as stream:
        frames = list(csv.DictReader(stream))[:args.max_frames]
    if not frames:
        raise ValueError('The sequence has no RGB frames.')
    timestamps = [float(frame['t_s']) for frame in frames]
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError('RGB frame timestamps must be strictly increasing.')
    measured_fps = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else metadata['fps']
    truth_path = sequence / 'evaluation/poses.csv'
    truth = {}
    if truth_path.exists():
        with truth_path.open(newline='', encoding='utf-8') as stream:
            world_truth = {int(row['frame']): transform_xy(*(float(row[k]) for k in ('x_m', 'y_m', 'yaw_rad')))
                           for row in csv.DictReader(stream)}
        origin = world_truth.get(int(frames[0]['frame']))
        if origin is not None:
            origin_inverse = np.linalg.inv(origin)
            truth = {frame: origin_inverse @ pose for frame, pose in world_truth.items()}
    cone_truth = load_truth(sequence, args.merge_orange)
    modes = ('stereo', 'mono') if args.mode == 'both' else (args.mode,)
    if 'stereo' in modes and camera.baseline <= 0:
        raise ValueError('Stereo mode requires a calibrated positive baseline.')
    odometry = {mode: VisualOdometry(camera) for mode in modes}
    maps = {mode: ConeMap() for mode in modes}
    stereo = Stereo(camera.width) if 'stereo' in modes else None
    poses = {mode: [] for mode in modes}
    scores = {mode: BoxScore() for mode in modes}
    coverage = {mode: [0, 0] for mode in modes}
    detector_times, depth_times = [], []
    vision_times = {mode: [] for mode in modes}
    with ExitStack() as resources:
        tracks_file = resources.enter_context((args.out / 'trajectory.csv').open('w', newline='', encoding='utf-8'))
        boxes_file = resources.enter_context((args.out / 'cones.csv').open('w', newline='', encoding='utf-8'))
        tracks = csv.writer(tracks_file)
        tracks.writerow(('frame', 't_s', 'mode', 'state', 'inliers', 'x_m', 'y_m', 'yaw_rad',
                         'truth_x_m', 'truth_y_m', 'truth_yaw_rad'))
        observations = csv.writer(boxes_file)
        observations.writerow(('frame', 'mode', 'class', 'confidence', 'x0', 'y0', 'x1', 'y1', 'forward_m', 'left_m'))
        writer = None
        if not args.no_video:
            writer = cv2.VideoWriter(str(args.out / 'detections.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                     measured_fps, (camera.width, camera.height))
            resources.callback(writer.release)
            if not writer.isOpened():
                raise OSError('Unable to open output MP4. Use --no-video to skip it.')
        for index, (frame, t) in enumerate(zip(frames, timestamps)):
            number = int(frame['frame'])
            left = read_bgr(sequence / frame['left'])
            if left.shape[:2] != (camera.height, camera.width):
                raise ValueError(f'Left RGB size differs from calibration on frame {number}')
            gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            disparity = None
            if stereo is not None:
                start = perf_counter()
                right = read_bgr(sequence / frame['right'])
                if right.shape != left.shape:
                    raise ValueError(f'Stereo image size mismatch on frame {number}')
                disparity = stereo.compute(gray, cv2.cvtColor(right, cv2.COLOR_BGR2GRAY))
                depth_times.append((perf_counter() - start) * 1000)
            detections, ms = detector(left)
            if index:
                detector_times.append(ms)
            for mode in modes:
                start = perf_counter()
                depth = disparity if mode == 'stereo' else None
                estimate, status, inliers = odometry[mode].step(gray, depth, t)
                ground = truth.get(number)
                poses[mode].append((number, status, estimate, ground))
                tracks.writerow((number, t, mode, status, inliers,
                                 *(pose_xy(estimate) if estimate is not None else ('',)*3),
                                 *(pose_xy(ground) if ground is not None else ('',)*3)))
                boxes = [Box(box.label, box.xyxy, box.score, cone_position(camera, box.xyxy, depth))
                         for box in detections]
                if estimate is not None:
                    maps[mode].update(estimate, boxes)
                if index:
                    vision_times[mode].append((perf_counter() - start) * 1000)
                coverage[mode][0] += sum(box.position is not None for box in boxes)
                coverage[mode][1] += len(boxes)
                if number in cone_truth:
                    scores[mode].update(boxes, cone_truth[number])
                for box in boxes:
                    observations.writerow((number, mode, box.label, box.score, *box.xyxy, *(box.position or ('', ''))))
                if writer is not None and mode == modes[0]:
                    preview = left.copy()
                    draw_boxes(preview, boxes)
                    cv2.putText(preview, f'{mode} VO   {status}   {inliers} inliers', (15, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                    writer.write(preview)
    draw_trajectories(args.out / 'trajectory.png', poses)
    landmarks = {mode: maps[mode].confirmed() for mode in modes}
    with (args.out / 'landmarks.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('mode', 'class', 'x_m', 'y_m', 'observations'))
        for mode, points in landmarks.items():
            writer.writerows((mode, *point) for point in points)
    return {
        'input': str(sequence), 'mode': 'replay', 'frames': len(frames), 'mean_input_fps': measured_fps,
        'label_source': metadata.get('label_source'),
        'detector_device': detector.device, 'detector_ms_after_warmup': stats(detector_times),
        'stereo_read_and_disparity_ms': stats(depth_times),
        'methods': {mode: {
            'detection': scores[mode].summary() if scores[mode].scored_frames else None,
            'localized_boxes': coverage[mode][0], 'detected_boxes': coverage[mode][1],
            'confirmed_landmarks': len(landmarks[mode]), 'geometry_and_odometry_ms': stats(vision_times[mode]),
            'odometry': odometry_summary(poses[mode], len(frames)),
        } for mode in modes},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--weights', type=Path, default=LOCAL_WEIGHTS)
    common.add_argument('--out', type=Path, required=True)
    common.add_argument('--conf', type=float, default=0.25)
    common.add_argument('--imgsz', type=int, help='Defaults to the ONNX export size or 640 for PyTorch.')
    common.add_argument('--device')
    common.add_argument('--merge-orange', action='store_true', help='Merge orange sizes for all models and labels.')
    common.add_argument('--max-frames', type=int)
    commands = parser.add_subparsers(dest='command', required=True)
    bench = commands.add_parser('benchmark', parents=[common])
    bench.add_argument('--split', type=Path, required=True)
    bench.add_argument('--data-yaml', type=Path, default=ROOT / 'data.yaml')
    sim = commands.add_parser('replay', parents=[common])
    sim.add_argument('--sequence', type=Path, required=True)
    sim.add_argument('--mode', choices=('both', 'stereo', 'mono'), default='both')
    sim.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames must be positive')
    if not 0 < args.conf <= 1:
        parser.error('--conf must be in (0, 1]')
    cv2.setNumThreads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    model_config = args.out.resolve() / '.ultralytics'
    model_config.mkdir()
    os.environ['YOLO_CONFIG_DIR'] = str(model_config)
    detector = Detector(args.weights, args.conf, args.imgsz, args.device, args.merge_orange)
    result = (benchmark if args.command == 'benchmark' else replay)(args, detector)
    result.update(weights=str(args.weights), confidence=args.conf, image_size=detector.size,
                  class_mapping=detector.names, merge_orange=args.merge_orange)
    report = json.dumps(result, indent=2, ensure_ascii=False)
    (args.out / 'summary.json').write_text(report + '\n', encoding='utf-8')
    print(f'Saved {args.out / "summary.json"}')


if __name__ == '__main__':
    main()
