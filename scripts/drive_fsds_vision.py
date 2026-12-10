"""Run the ADS-DV using only camera observations and score it against FSDS."""

import argparse
from collections import Counter, deque
import csv
from dataclasses import replace
import json
from math import atan2, pi
import os
from pathlib import Path
from time import perf_counter, sleep

import cv2
import numpy as np

from common import ROOT
from ddt_course import EVENTS, DemoObserver, RaceObserver, fixture
from ddt_mission import Demonstration, Mission
from lidar_landmark_odometry import LidarLandmarkOdometry, RawLidar
from skidpad_visual_odometry import SkidpadVisualOdometry
from record_fsds_rgb import FSDS, VEHICLE, centerline, project_labels, referee_cones, vehicle_pose_from_image
from vision_detection import Box, Detector, OnnxConeDetector, draw_boxes
from vision_geometry import Camera, Stereo, VisualOdometry, cone_position, ground_height_from_pair, pose_xy, transform_xy
from vision_imu import InertialConeOdometry, RawImu
from vision_lidar import ConeRangeScore, LidarFusion
from vision_loop import ConeOdometry, rgb_loop_motion
from vision_pipeline import draw_trajectories, odometry_summary


def pixel_bytes(response):
    data = response[b'image_data_uint8']
    return np.array(data, dtype=np.uint8) if isinstance(data, list) else np.frombuffer(data, np.uint8)


def decode(response):
    image = cv2.imdecode(pixel_bytes(response), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Unable to decode FSDS RGB.')
    return image


class CameraInput:
    def __init__(self, client):
        self.client = client
        # Compare the simulator's raw channel layout to its PNG path while parked.
        reference = decode(client.read_cameras()[0])
        raw = self.raw(client.read_cameras(compress=False)[0])
        if raw.shape[2] == 4:
            direct, swapped = cv2.COLOR_BGRA2BGR, cv2.COLOR_RGBA2BGR
        else:
            direct, swapped = None, cv2.COLOR_RGB2BGR
        errors = []
        for code in (direct, swapped):
            converted = raw if code is None else cv2.cvtColor(raw, code)
            delta = converted[::8, ::8].astype(np.float32) - reference[::8, ::8]
            errors.append(float(np.mean(np.abs(delta))))
        self.code = (direct, swapped)[int(np.argmin(errors))]
        if min(errors) > 12:
            raise RuntimeError(f'Could not validate the raw FSDS color layout: {errors}')
        print(f'Raw stereo channels verified against PNG, mean difference {min(errors):.2f}/255.', flush=True)

    @staticmethod
    def raw(response):
        width, height = response[b'width'], response[b'height']
        values = pixel_bytes(response)
        channels = values.size // (width * height)
        if channels not in (3, 4) or values.size != channels * width * height:
            raise ValueError(f'Unexpected raw image size {values.size} for {width}x{height}.')
        return values.reshape(height, width, channels)

    def read(self):
        left, right = self.client.read_cameras(compress=False)
        images = (self.raw(left), self.raw(right))
        if self.code is not None:
            images = tuple(cv2.cvtColor(image, self.code) for image in images)
        return left, right, *images


class LiveLoop:
    """Search only already observed RGB keyframes, with the replay's PnP verification."""

    def __init__(self, camera):
        self.camera = camera
        self.orb = cv2.ORB_create(nfeatures=1200, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.mask = np.zeros((camera.height, camera.width), np.uint8)
        self.mask[round(camera.cy + 10):round(camera.height * 0.91)] = 255
        self.history = []
        self.last_check = -np.inf
        self.last_loop = -np.inf
        self.events = []

    def step(self, gray, disparity, t, pose):
        if t - self.last_check < 0.55:
            return None
        self.last_check = t
        keypoints, features = self.orb.detectAndCompute(gray, self.mask)
        if features is None:
            return None
        pixels = np.array([point.pt for point in keypoints], dtype=np.float32)
        u, v = np.rint(pixels).astype(int).T
        points = self.camera.camera_points(pixels, disparity[v, u])
        correction = None
        if t - self.last_loop >= 10:
            candidate_poses = []
            for old_t, old_pose, old_features, old_points in self.history:
                relative = np.linalg.inv(old_pose) @ pose
                distance = np.linalg.norm(relative[:2, 2])
                if t - old_t >= 22 and distance <= 9 and abs(pose_xy(relative)[2]) <= 0.5:
                    candidate_poses.append((distance, old_t, old_pose, old_features, old_points))
            best = None
            for _, old_t, old_pose, old_features, old_points in sorted(candidate_poses, key=lambda row: row[0])[:6]:
                result = rgb_loop_motion(self.matcher, self.camera, old_features, old_points, features, pixels)
                if result is None:
                    continue
                count, relative = result
                candidate = old_pose @ relative @ np.linalg.inv(pose)
                if count >= 30 and abs(pose_xy(candidate)[2]) <= 0.45 and (best is None or count > best[0]):
                    best = (count, old_t, candidate)
            if best is not None:
                count, old_t, correction = best
                pose = correction @ pose
                self.last_loop = t
                self.events.append({'time_s': t, 'matched_time_s': old_t, 'inliers': count})
        self.history.append((t, pose.copy(), features, points))
        return correction


def boundary_at(points, lookahead):
    if not points:
        return None
    points = np.array(points)
    # Group repeated observations by station so they cannot dominate the fit.
    stations = np.floor(points[:, 0] / 1.65)
    xy = np.array([np.median(points[stations == station], axis=0) for station in np.unique(stations)])
    x, y = xy.T
    weight = 1 / (1 + np.abs(x - lookahead) / 2)
    offset = x - lookahead
    if len(xy) == 1 or np.ptp(x) < 1:
        return float(np.average(y, weights=weight)), 0.0, len(xy)
    design = np.column_stack((np.ones(len(x)), offset))
    if len(xy) >= 4 and np.ptp(x) > 4:
        # A regularized quadratic accommodates the 11 m test bend.
        design = np.column_stack((design, offset**2))
        normal = design.T @ (design * weight[:, None]) + np.diag([0.001, 0.2, 14.0])
    else:
        normal = design.T @ (design * weight[:, None]) + np.diag([0.001, 0.6])
    fit = np.linalg.solve(normal, design.T @ (y * weight))
    return float(fit[0]), float(np.clip(fit[1], -1, 1)), len(xy)


class VisionDriver:
    def __init__(self, camera, weights, speed, steering_sign, disparity_width, detector_size=640,
                 onnx_provider=None, onnx_device=0):
        self.camera = camera
        self.detector = (OnnxConeDetector(weights, 0.25, detector_size, onnx_provider, onnx_device) if onnx_provider
                         else Detector(weights, 0.25, detector_size, None, False))
        self.disparity_width = min(camera.width, disparity_width)
        self.scale = self.disparity_width / camera.width
        # The active range starts at 1.3 m, which requires fewer than 48 px
        # at the default processing size and this camera's 120 mm baseline.
        max_disparity = 48 if self.scale < 1 else 128
        self.stereo = Stereo(self.disparity_width, max_disparity)
        self.vo = VisualOdometry(camera)
        self.fusion = ConeOdometry()
        self.inertial = None
        self.zed = None
        self.lidar = None
        self.lidar_odometry = None
        self.skidpad_odometry = None
        self.lidar_stream = None
        self.last_lidar_scan = None
        self.visual_alignment = np.eye(3)
        self.last_control_pose = None
        self.stereo_shadow = None
        self.stereo_loop = None
        self.stereo_estimate = None
        self.mission = None
        self.loop = LiveLoop(camera)
        self.history = deque()
        self.target_speed = speed
        self.sign = steering_sign
        self.speed = 0.0
        self.steering = 0.0
        self.previous_t = None
        self.caution_until = -np.inf

    @staticmethod
    def odometry_cones(boxes):
        return [(box.label, np.asarray(box.position)) for box in boxes
                if box.position is not None and box.score > 0.45 and box.label != 'unknown'
                and 2 < box.position[0] < 14 and abs(box.position[1]) < 9]

    def update(self, left, right, t, stamp, scan=None):
        start = perf_counter()
        if self.zed is not None:
            self.zed.submit(left, right, stamp)
        after_submit = perf_counter()
        backlog = []
        if self.lidar_stream is not None:
            backlog = self.lidar_stream.take_until(stamp)
            if backlog:
                self.last_lidar_scan = backlog[-1]
            scan = self.last_lidar_scan
        gray, gray_right = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (left, right))
        if self.scale < 1:
            size = (self.disparity_width, round(self.camera.height * self.scale))
            reduced = [cv2.resize(im, size, interpolation=cv2.INTER_AREA) for im in (gray, gray_right)]
            sparse_scale_disparity = self.stereo.compute(*reduced)
            disparity = cv2.resize(sparse_scale_disparity, (self.camera.width, self.camera.height),
                                   interpolation=cv2.INTER_NEAREST) / self.scale
        else:
            disparity = self.stereo.compute(gray, gray_right)
        after_disparity = perf_counter()
        found, detector_ms = self.detector(left)
        self.perception_timing = ((after_submit - start) * 1000, (after_disparity - after_submit) * 1000, detector_ms)
        stereo_boxes = [Box(box.label, box.xyxy, box.score, cone_position(self.camera, box.xyxy, disparity))
                        for box in found]
        boxes = stereo_boxes
        if self.lidar is not None:
            boxes = self.lidar.fuse(stereo_boxes, scan, stamp, self.speed, self.inertial)
        cones = self.odometry_cones(boxes) if self.zed is None else []
        raw = self.vo.step(gray, disparity, t)[0] if self.zed is None else None
        if self.stereo_shadow is not None:
            shadow_pose, shadow_state, _ = self.stereo_shadow.step(raw, self.odometry_cones(stereo_boxes), stamp)
            if shadow_pose is not None:
                shadow_correction = self.stereo_loop.step(gray, disparity, t, shadow_pose)
                if shadow_correction is not None:
                    shadow_pose = shadow_correction @ shadow_pose
                    self.stereo_shadow.pose = shadow_pose
            self.stereo_estimate = shadow_state, shadow_pose
        if self.zed is not None:
            pose, state, motion = self.zed.pose_for_frame(stamp)
            self.speed = self.zed.speed
        elif self.inertial is None:
            pose, state, motion = self.fusion.step(raw, cones)
            if self.previous_t is not None and motion is not None and state != 'predicted':
                dt = max(0.015, t - self.previous_t)
                instantaneous = np.hypot(*motion[:2, 2]) / dt
                if instantaneous < 8:
                    self.speed = 0.80 * self.speed + 0.20 * instantaneous
        else:
            pose, state, motion = self.inertial.step(raw, cones, stamp)
            self.speed = self.inertial.speed
            if raw is None:
                self.vo.reseed(gray, disparity, t)
        if self.lidar_odometry is not None:
            visual_prior = self.visual_alignment @ pose if pose is not None else None
            for older in backlog[:-1]:
                self.lidar_odometry.step(older, older[0], self.inertial)
            registered = self.lidar_odometry.step(scan, stamp, self.inertial, visual_prior)
            if registered is not None:
                if pose is not None:
                    self.visual_alignment = registered @ np.linalg.inv(pose)
                pose = registered
                self.speed = self.lidar_odometry.speed
                state = 'lidar_imu' if self.lidar_odometry.inliers else 'lidar_prediction'
            elif pose is not None:
                pose = visual_prior
                state = 'visual_fallback'
            if pose is not None and self.last_control_pose is not None:
                motion = np.linalg.inv(self.last_control_pose) @ pose
            self.last_control_pose = pose
        if self.skidpad_odometry is not None:
            pose, motion = self.skidpad_odometry.step(t, boxes, motion, self.speed)
            self.speed = self.skidpad_odometry.speed
            state = 'skidpad_visual_map'
        if self.previous_t is not None and t - self.previous_t > 0.28:
            self.caution_until = t + 1.5
        self.previous_t = t
        lane = [(box.label, box.position) for box in boxes if box.label in ('blue', 'yellow')
                and box.position is not None and box.score >= 0.36 and 1.5 <= box.position[0] <= 14]
        if pose is None:
            self.history.clear()
            if self.zed is not None:
                return (0, 0, 1), None, state, None, boxes
            if self.mission is not None:
                gate_pose = None
                if (self.inertial is not None and motion is not None and isinstance(self.mission, Mission)
                        and self.mission.skidpad is None and self.mission.gate.can_bridge(t, self.mission.travel)):
                    gate_pose = self.inertial.pose
                self.mission.update(t, gate_pose, motion, boxes if gate_pose is None else [], self.speed)
                if self.mission.skidpad is None and self.mission.state in ('approach', 'driving'):
                    sides = {label: [point for color, point in lane if color == label]
                             for label in ('blue', 'yellow')}
                    if all(sides.values()):
                        target = self.lane_target(sides, 3.4)
                        if target is not None:
                            return self.control(target, 1.35), None, state, target, boxes
            return (0, 0, 1), None, state, None, boxes
        correction = (self.loop.step(gray, disparity, t, pose)
                      if self.zed is None and self.lidar_odometry is None and self.skidpad_odometry is None
                      and state != 'predicted'
                      else None)
        if correction is not None:
            pose = correction @ pose
            localizer = self.inertial if self.inertial is not None else self.fusion
            localizer.pose = pose
            self.history = deque((time, correction @ old_pose, points) for time, old_pose, points in self.history)
        if self.mission is not None:
            self.mission.update(t, pose, motion, boxes, self.speed, correction)
            override = self.mission.override(self.steering, self.sign)
            if override is not None:
                return override, pose, state, None, boxes
        if state != 'predicted':
            if lane:
                self.history.append((t, pose, lane))
        while self.history and t - self.history[0][0] > 0.9:
            self.history.popleft()
        target = self.target(pose)
        if target is None:
            return (0, self.steering, 0.65), pose, state, None, boxes
        requested = self.target_speed
        if self.mission is not None and t < self.caution_until:
            requested = min(requested, 1.8)
        if self.mission is not None and self.mission.skidpad is not None and self.mission.skidpad.turn != 0:
            requested = min(requested, 2.25)
        return self.control(target, requested), pose, state, target, boxes

    def control(self, target, requested):
        forward, leftward = target
        desired = self.sign * atan2(2 * 1.6 * leftward, forward**2 + leftward**2) / 0.48
        self.steering = float(np.clip(0.35 * self.steering + 0.65 * desired, -0.50, 0.50))
        if abs(self.steering) > 0.33:
            requested *= 0.80
        speed_error = requested - self.speed
        throttle = float(np.clip(0.09 + 0.16 * speed_error, 0, 0.28))
        brake = float(np.clip(-0.24 * speed_error, 0, 0.4))
        if self.mission is not None:
            if speed_error < -0.18:
                throttle = 0.
            else:
                brake = 0.
        return throttle, self.steering, brake

    def target(self, pose):
        if self.mission is not None and self.mission.skidpad is not None:
            return self.mission.skidpad.target(pose, self.speed)
        inverse = np.linalg.inv(pose)
        sides = {'blue': [], 'yellow': []}
        for _, old_pose, cones in self.history:
            motion = inverse @ old_pose
            for label, point in cones:
                forward, leftward = (motion @ [*point, 1])[:2]
                if 1.1 < forward < 11.5 and -6 < leftward < 6:
                    sides[label].append((forward, leftward))
        lookahead = float(np.clip(3.4 + 0.35 * self.speed, 3.4, 4.8))
        return self.lane_target(sides, lookahead)

    @staticmethod
    def lane_target(sides, lookahead):
        blue, yellow = (boundary_at(sides[label], lookahead) for label in ('blue', 'yellow'))
        if blue is not None and yellow is not None and 2.5 <= blue[0] - yellow[0] <= 6.7:
            return lookahead, (blue[0] + yellow[0]) / 2
        alternatives = [(support, y - side * 2.1 * np.hypot(1, slope))
                        for edge, side in ((blue, 1), (yellow, -1)) if edge is not None
                        for y, slope, support in (edge,)]
        if alternatives:
            _, target = max(alternatives, key=lambda pair: (pair[0], -abs(pair[1])))
            if abs(target) <= 3.5:
                return lookahead, target
        return None


class TrackScore:
    """The reference track is used only by the evaluator and simulation stop condition."""

    def __init__(self, line):
        self.line = line
        self.edges = np.roll(line, -1, axis=0) - line
        self.lengths = np.linalg.norm(self.edges, axis=1)
        self.station = np.r_[0, np.cumsum(self.lengths)[:-1]]
        self.total = float(self.lengths.sum())
        self.previous = None
        self.progress = 0.0

    def step(self, xy):
        offset = xy - self.line
        fraction = np.clip(np.einsum('ij,ij->i', offset, self.edges) / self.lengths**2, 0, 1)
        delta = offset - fraction[:, None] * self.edges
        best = int(np.argmin(np.linalg.norm(delta, axis=1)))
        x, y = self.edges[best]
        left = float(np.array([-y, x]) @ delta[best] / self.lengths[best])
        station = self.station[best] + fraction[best] * self.lengths[best]
        if self.previous is not None:
            self.progress += float((station - self.previous + self.total / 2) % self.total - self.total / 2)
        self.previous = station
        return left


def run(args):
    if args.zed_optics is not None:
        from windows_scheduling import prefer_responsive_scheduling
        prefer_responsive_scheduling()
    cv2.setNumThreads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    cache = args.out / '.ultralytics'
    cache.mkdir()
    os.environ['YOLO_CONFIG_DIR'] = str(cache.resolve())
    physical = Camera(**json.loads((args.config / 'camera.json').read_text(encoding='utf-8')))
    # Load and warm YOLO before opening the actuators.
    client = FSDS(args.port)
    imu = None
    zed = None
    lidar_stream = None
    try:
        truth_cones, world_origin = referee_cones(client.call('getRefereeState'))
        images = tuple(map(decode, client.read_cameras()))
        camera = replace(physical, mount_height=ground_height_from_pair(physical, *images))
        provider = args.onnx_provider
        if provider is None and args.zed_optics is not None and args.weights.suffix.lower() == '.onnx':
            provider = 'cpu'
        driver = VisionDriver(camera, args.weights, args.speed, args.steering_sign,
                              args.disparity_width, args.detector_size, provider, args.onnx_device)
        driver.detector(images[0])
        inputs = CameraInput(client)
        if args.imu:
            imu = RawImu(args.port, args.imu_hz)
            imu.start()
            sleep(1.35)
            yaw_bias, acceleration_bias = imu.calibrate()
            if args.zed_optics is None:
                driver.inertial = InertialConeOdometry(imu, yaw_bias, acceleration_bias)
            print(f'Stationary IMU biases: yaw {yaw_bias:+.5f} rad/s, forward {acceleration_bias:+.4f} m/s^2.',
                  flush=True)
        if args.lidar:
            driver.lidar = LidarFusion(camera, camera.mount_height - physical.mount_height)
            if args.lidar_odometry:
                driver.lidar_odometry = LidarLandmarkOdometry(camera.mount_height - physical.mount_height)
            if imu is not None:
                driver.stereo_shadow = InertialConeOdometry(imu, yaw_bias, acceleration_bias)
                driver.stereo_loop = LiveLoop(camera)
            scan_stamp, points = client.read_lidar()
            if not scan_stamp or not len(points):
                raise RuntimeError('The simulated LiDAR did not produce a point cloud.')
            if args.lidar_odometry:
                lidar_stream = RawLidar(FSDS(args.port))
                driver.lidar_stream = lidar_stream
                driver.last_lidar_scan = (scan_stamp, points)
                lidar_stream.thread.start()
            print(f'Native LiDAR operating: {len(points)} returns in the first scan.', flush=True)
        if args.mission == 'demonstration':
            driver.mission = Demonstration()
            evaluator = DemoObserver(fixture(args.mission), world_origin)
        elif args.mission is not None:
            native_skidpad = args.zed_optics is not None and args.mission == 'skidpad'
            driver.mission = Mission(args.mission, verified_skidpad=(args.verify_skidpad or args.skidpad_visual_map
                                                                    or native_skidpad))
            if native_skidpad:
                driver.mission.skidpad.arc_inset = 0.40
            if args.skidpad_visual_map:
                driver.skidpad_odometry = SkidpadVisualOdometry(camera, driver.mission.gate.pair)
                driver.mission.skidpad.set_reference(driver.skidpad_odometry.origin, arc_inset=0.40)
            evaluator = RaceObserver(fixture(args.mission), world_origin)
        else:
            evaluator = TrackScore(centerline() - world_origin)
        client.call('enableApiControl', True, VEHICLE)
        try:
            if args.zed_optics is not None:
                from live_zed_fsds import LiveZedOdometry
                client.controls(0, 0, 1)
                zed = LiveZedOdometry(args.zed_vendor, args.zed_optics, args.zed_port, physical, imu, args.out)
                zed.warm_up(inputs)
                driver.zed = zed
            result = capture(args, client, inputs, physical, driver, evaluator, truth_cones, world_origin)
        finally:
            client.controls(0, 0, 1)
            client.call('enableApiControl', False, VEHICLE)
        if imu is not None:
            imu.close()
            result['imu'] = imu.export(args.out / 'imu.csv')
            result['imu'].update(gyro_z_bias_rad_s=yaw_bias, forward_bias_m_s2=acceleration_bias)
            if driver.inertial is not None:
                result['imu']['unavailable_intervals'] = driver.inertial.unavailable_intervals
                with (args.out / 'imu_yaw.csv').open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(('stamp_ns', 'imu_integrated_yaw_rad', 'visual_delta_yaw_rad'))
                    writer.writerows(driver.inertial.yaw_samples)
        if zed is not None:
            result['zed_gen3'] = zed.summary()
        if provider:
            result['cone_detector_backend'] = f'onnxruntime-{provider}-fp32'
            if provider != 'cpu':
                result['cone_detector_device'] = args.onnx_device
        (args.out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(result, indent=2), flush=True)
    finally:
        if zed is not None:
            zed.close()
        if lidar_stream is not None:
            lidar_stream.close()
        if imu is not None:
            imu.close()
        client.connection.close()


def capture(args, client, inputs, physical, driver, evaluator, truth_cones, world_origin):
    timestamps = []
    errors, timings, rows = [], [], []
    state_counts = Counter()
    writer = cv2.VideoWriter(str(args.out / 'closed_loop.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), args.fps,
                             (physical.width, physical.height))
    if not writer.isOpened():
        raise OSError('Unable to open the closed-loop video output.')
    outside_since = blind_since = None
    origin = first_stamp = None
    reason = 'frame_limit'
    conflicting_requests = 0
    rejected_pairs = consecutive_rejected = 0
    range_score = ConeRangeScore() if driver.lidar is not None else None
    shadow_rows = []
    try:
        with (args.out / 'closed_loop.csv').open('w', newline='', encoding='utf-8') as stream:
            log = csv.writer(stream)
            log.writerow(('frame', 't_s', 'stamp_ns', 'vision_state', 'est_x_m', 'est_y_m', 'est_yaw_rad',
                          'truth_x_m', 'truth_y_m', 'truth_yaw_rad', 'track_error_m', 'progress_m',
                          'estimated_speed_m_s', 'throttle', 'steer', 'brake',
                          'target_forward_m', 'target_left_m', 'cones', 'step_ms', 'mission_state',
                          'mission_laps', 'skidpad_phase_rad', 'lidar_landmarks_visible', 'lidar_inliers',
                          'capture_ms', 'zed_submit_ms', 'disparity_ms', 'detector_ms'))
            for i in range(args.frames):
                start = perf_counter()
                scan = client.read_lidar() if driver.lidar is not None and driver.lidar_stream is None else None
                left_response, right_response, left, right = inputs.read()
                capture_ms = (perf_counter() - start) * 1000
                stamp = left_response[b'time_stamp']
                if abs(stamp - right_response[b'time_stamp']) > 6_000_000:
                    if args.mission is None:
                        raise RuntimeError('The current left and right RGB pair is out of sync.')
                    rejected_pairs += 1
                    consecutive_rejected += 1
                    if consecutive_rejected >= 3:
                        reason = 'stereo_sync_failure'
                        client.controls(0, 0, 1)
                        break
                    continue
                consecutive_rejected = 0
                first_stamp = stamp if first_stamp is None else first_stamp
                t = (stamp - first_stamp) / 1e9
                if timestamps and t <= timestamps[-1]:
                    continue
                command, estimate, state, target, boxes = driver.update(left, right, t, stamp, scan)
                actual = vehicle_pose_from_image(left_response, physical)
                ground_pose = transform_xy(*actual)
                origin = np.linalg.inv(ground_pose) if origin is None else origin
                actual_local = origin @ ground_pose
                race = driver.mission is not None
                conflict = race and command[0] > 0 and command[2] > 0
                conflicting_requests += int(conflict)
                lateral = evaluator.step(t, actual) if race else evaluator.step(actual[:2])
                boundary = evaluator.course.width / 2 if race else 2.1
                outside_since = t if abs(lateral) > boundary and outside_since is None else outside_since
                if abs(lateral) <= boundary:
                    outside_since = None
                if isinstance(evaluator, DemoObserver):
                    evaluator.observe_command(driver.mission.state, command)
                braking = race and driver.mission.holding
                blind_since = t if target is None and not braking and blind_since is None else blind_since
                if target is not None or braking:
                    blind_since = None
                if driver.lidar_stream is not None and driver.lidar_stream.failure is not None:
                    reason = 'lidar_stream_failure'
                elif conflict:
                    reason = 'conflicting_control_requests'
                elif state == 'zed_inertial_timeout':
                    reason = 'gen3_inertial_only_timeout'
                elif outside_since is not None and t - outside_since >= 0.65:
                    reason = 'sustained_out_of_lane'
                elif blind_since is not None and t - blind_since >= (30 if race else 4):
                    reason = 'no_lane_target'
                elif race and driver.mission.finished:
                    reason = 'mission_finished'
                elif not race and evaluator.progress >= args.laps * evaluator.total:
                    reason = 'completed_lap_target'
                elif t >= args.duration:
                    reason = 'time_limit'
                finished = reason != 'frame_limit'
                client.controls(*(command if not finished else (0, 0, 1)))
                if range_score is not None and i % 3 == 0:
                    truth_pose = (*tuple(actual[:2] - world_origin), actual[2])
                    truth_boxes = project_labels(driver.camera, truth_cones, truth_pose)
                    range_score.update(driver.lidar.stereo_boxes, driver.lidar.lidar_boxes, truth_boxes)
                timestamps.append(t)
                errors.append(lateral)
                state_counts[state] += 1
                rows.append((i, state, estimate, actual_local))
                if driver.stereo_estimate is not None:
                    shadow_rows.append((i, *driver.stereo_estimate, actual_local))
                elapsed = (perf_counter() - start) * 1000
                timings.append(elapsed)
                mission = driver.mission
                phase = mission.skidpad.phase if mission is not None and mission.skidpad is not None else ''
                lidar = driver.lidar_odometry
                log.writerow((i, t, stamp, state, *(pose_xy(estimate) if estimate is not None else ('',) * 3),
                              *pose_xy(actual_local), lateral, evaluator.progress, driver.speed, *command,
                              *(target or ('', '')), len(boxes), elapsed, mission.state if mission else '',
                              mission.laps if mission else '', phase, lidar.point_count if lidar else '',
                              lidar.inliers if lidar else '', capture_ms, *driver.perception_timing))
                left = left.copy()
                draw_boxes(left, boxes)
                label = 'Stereo + IMU' if args.imu else ('Stereo' if args.lidar else 'Camera-only')
                if driver.zed is not None:
                    label = f'Gen3 | {args.mission}'
                if args.lidar:
                    label += ' + LiDAR'
                text = f'{label}  {state}  {driver.speed:.1f} m/s  {evaluator.progress:.0f} m'
                cv2.rectangle(left, (4, 4), (min(720, physical.width - 1), 34), (25, 25, 25), -1)
                cv2.putText(left, text, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
                if driver.zed is not None:
                    stage = mission.state
                    if isinstance(mission, Mission):
                        stage += f'  |  Finish count {mission.laps}/{mission.lap_goal}'
                    cv2.rectangle(left, (4, 35), (min(520, physical.width - 1), 59), (25, 25, 25), -1)
                    cv2.putText(left, stage, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (255, 255, 255), 1, cv2.LINE_AA)
                writer.write(left)
                if i % 50 == 0 or finished:
                    stream.flush()
                    print(f'{i:4d}  {t:6.1f} s  {evaluator.progress:6.1f} m  lateral {lateral:+.2f} m  {state}',
                          flush=True)
                if finished:
                    break
                sleep(max(0, 1 / args.fps - (perf_counter() - start)))
    finally:
        writer.release()
    referee = client.call('getRefereeState')
    name = 'ZED SDK Gen3' if driver.zed else ('stereo + imu' if args.imu else 'stereo + loop')
    lidar_metrics = {}
    if range_score is not None:
        name += ' + lidar'
        lidar_metrics = {'lidar': driver.lidar.summary(), 'cone_range_comparison': range_score.summary()}
    if driver.lidar_odometry is not None:
        lidar_metrics['lidar_odometry'] = driver.lidar_odometry.summary()
        lidar_metrics['lidar_odometry']['asynchronous_capture'] = driver.lidar_stream is not None
        if driver.lidar_stream is not None and driver.lidar_stream.failure is not None:
            lidar_metrics['lidar_odometry']['reader_error'] = str(driver.lidar_stream.failure)
    trajectories = {name: rows}
    if shadow_rows:
        trajectories['stereo + imu'] = shadow_rows
        paired = [(main, comparison) for main, comparison in zip(rows, shadow_rows)
                  if main[2] is not None and comparison[2] is not None]
        lidar_metrics['pose_comparison'] = {
            'stereo_imu': odometry_summary(shadow_rows, len(rows)),
            'paired_frames': len(paired),
        }
        if paired:
            lidar_metrics['pose_comparison'].update(
                paired_stereo_imu=odometry_summary([comparison for _, comparison in paired], len(paired)),
                paired_lidar_stereo_imu=odometry_summary([main for main, _ in paired], len(paired)),
            )
    draw_trajectories(args.out / 'trajectory.png', trajectories)
    if driver.mission is not None:
        mission = driver.mission
        result = evaluator.result(referee[b'doo_counter'], mission.state, reason)
        if isinstance(mission, Mission):
            result.update(visual_laps=mission.laps, visual_gates=mission.gate.debug_events,
                          estimated_skidpad_order=mission.skidpad.completed if mission.skidpad else [])
            if args.verify_skidpad or args.skidpad_visual_map or (driver.zed and args.mission == 'skidpad'):
                result['verified_gate_events_onboard'] = mission.skidpad.crossings
                result['skidpad_gate_observations'] = len(mission.skidpad.gate_samples)
                result['skidpad_arc_inset_m'] = mission.skidpad.arc_inset
            if driver.skidpad_odometry is not None:
                result['skidpad_visual_map'] = driver.skidpad_odometry.summary()
        result['pass_tested_checks'] = result['pass_tested_checks'] and conflicting_requests == 0
        result.update(conflicting_request_frames=conflicting_requests,
                      rejected_stereo_pairs=rejected_pairs,
                      frames=len(rows), duration_s=timestamps[-1], target_speed_m_s=args.speed,
                      mean_camera_hz=(len(timestamps) - 1) / max(0.001, timestamps[-1]),
                      pose=odometry_summary(rows, len(rows)), state_counts=state_counts,
                      causal_loop_closures=driver.loop.events)
        result.update(lidar_metrics)
        return result
    return {'reason': reason, 'target_laps': args.laps, 'target_speed_m_s': args.speed,
            'localization': 'stereo, cones, causal loop and raw IMU' if args.imu else 'stereo, cones and causal loop',
            'disparity_width': driver.disparity_width,
            'frame_count': len(timestamps), 'duration_s': timestamps[-1],
            'mean_camera_hz': (len(timestamps) - 1) / max(0.001, timestamps[-1]),
            'track_length_m': evaluator.total, 'progress_m': evaluator.progress,
            'completed_track_lengths': int(max(0, evaluator.progress) // evaluator.total),
            'referee_lap_times_s': referee[b'laps'], 'cone_hits': referee[b'doo_counter'],
            'outside_lane_frames': int(np.count_nonzero(np.abs(errors) > 2.1)),
            'cross_track_rmse_m': float(np.sqrt(np.mean(np.square(errors)))),
            'cross_track_p95_m': float(np.percentile(np.abs(errors), 95)),
            'cross_track_max_m': float(np.max(np.abs(errors))),
            'pose': odometry_summary(rows, len(rows)), 'pose_states': state_counts,
            'causal_loop_closures': driver.loop.events,
            'control_step_ms_median': float(np.median(timings[1:] or timings)), **lidar_metrics}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=ROOT / 'runs/external_weights/zawar_fsoco_yolov8m.pt')
    parser.add_argument('--onnx-provider', choices=('cpu', 'cuda', 'directml'),
                        help='Use the direct ONNX Runtime detector with this provider.')
    parser.add_argument('--onnx-device', type=int, default=0)
    parser.add_argument('--port', type=int, default=41451)
    parser.add_argument('--frames', type=int, default=1800)
    parser.add_argument('--fps', type=float, default=12.0)
    parser.add_argument('--speed', type=float, default=3.2)
    parser.add_argument('--steering-sign', type=int, choices=(-1, 1), default=-1)
    parser.add_argument('--duration', type=float, default=115.0)
    parser.add_argument('--laps', type=int, default=2)
    parser.add_argument('--disparity-width', type=int, default=640)
    parser.add_argument('--detector-size', type=int, default=640)
    parser.add_argument('--imu', action='store_true')
    parser.add_argument('--imu-hz', type=int, metavar='20..1000', default=100,
                        help='Target poll rate for the FSDS raw IMU.')
    parser.add_argument('--zed-vendor', type=Path)
    parser.add_argument('--zed-optics', type=Path, help='Use stock ZED SDK Gen3 for live mission localization.')
    parser.add_argument('--zed-port', type=int, default=30600)
    parser.add_argument('--lidar', action='store_true')
    parser.add_argument('--lidar-odometry', action='store_true')
    parser.add_argument('--verify-skidpad', action='store_true')
    parser.add_argument('--skidpad-visual-map', action='store_true')
    parser.add_argument('--mission', choices=EVENTS)
    options = parser.parse_args()
    if options.onnx_provider and options.weights.suffix.lower() != '.onnx':
        parser.error('--onnx-provider requires ONNX detector weights.')
    if not 20 <= options.imu_hz <= 1000:
        parser.error('--imu-hz must be between 20 and 1000.')
    if options.zed_optics is not None and (options.zed_vendor is None or options.mission is None
                                         or not options.imu or options.lidar or options.skidpad_visual_map):
        parser.error('--zed-optics requires --zed-vendor, --mission and --imu, with no alternate localizer.')
    if not 1024 <= options.zed_port <= 65532 or options.zed_port % 2:
        parser.error('--zed-port must be an even, non-privileged port.')
    if options.lidar_odometry and not (options.lidar and options.imu):
        parser.error('--lidar-odometry requires --lidar and --imu')
    if options.verify_skidpad and options.mission != 'skidpad':
        parser.error('--verify-skidpad requires --mission skidpad')
    if options.skidpad_visual_map and (options.mission != 'skidpad' or not options.imu or options.lidar):
        parser.error('--skidpad-visual-map requires --mission skidpad and --imu without --lidar')
    if (min(options.frames, options.fps, options.speed, options.duration, options.laps) <= 0
            or options.speed > 8 or options.disparity_width < 160):
        parser.error('Use positive duration, frame count, frame rate, lap target and a speed of at most 8 m/s.')
    run(options)
