"""Record synchronized FSDS Scene cameras and separate scoring references."""

import argparse
import csv
from dataclasses import asdict, replace
from math import atan2, cos, pi, radians, sin, tan
import json
import socket
from pathlib import Path
from time import monotonic, sleep

import cv2
import msgpack
import numpy as np
from scipy.spatial.transform import Rotation

from vision_detection import read_bgr
from vision_geometry import Camera, ground_height_from_pair, transform_xy
from vision_lidar import LIDAR_NAME, LIDAR_SETTINGS
from ddt_course import EVENTS, fixture


VEHICLE = 'FSCar'


class FSDS:
    """Small synchronous MessagePack-RPC client for the stock FSDS server."""

    def __init__(self, port):
        self.connection = socket.create_connection(('127.0.0.1', port), timeout=8)
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.unpacker = msgpack.Unpacker(raw=True)
        self.request = 0

    def call(self, method, *args):
        self.request += 1
        self.connection.sendall(msgpack.packb([0, self.request, method, args], use_bin_type=False))
        while True:
            for kind, request, error, response in self.unpacker:
                if kind != 1 or request != self.request:
                    raise RuntimeError(f'Unexpected RPC response for {method}')
                if error is not None:
                    raise RuntimeError(f'FSDS {method}: {error!r}')
                return response
            data = self.connection.recv(65536)
            if not data:
                raise ConnectionError(f'FSDS closed the connection during {method}')
            self.unpacker.feed(data)

    def read_cameras(self, compress=True):
        requests = [{'camera_name': name, 'image_type': 0, 'compress': compress, 'pixels_as_float': False}
                    for name in ('rgb_left', 'rgb_right')]
        return self.call('simGetImages', requests, VEHICLE)

    def read_lidar(self):
        scan = self.call('getLidarData', LIDAR_NAME, VEHICLE)
        # The RPC response also contains the simulator's global pose. Leave it unused.
        return int(scan[b'time_stamp']), np.asarray(scan[b'point_cloud'], dtype=np.float32).reshape(-1, 3)

    def controls(self, throttle, steering, brake):
        controls = dict(throttle=float(throttle), steering=float(steering), brake=float(brake),
                        handbrake=False, is_manual_gear=False, manual_gear=0, gear_immediate=True)
        self.call('setCarControls', controls, VEHICLE)


def centerline():
    """Counterclockwise stadium with a straight, an 11 m bend and a 4.2 m lane."""
    x1, x2, radius = -15, 27, 11
    bottom = np.column_stack((np.linspace(x1, x2, 85, endpoint=False), np.zeros(85)))
    theta = np.linspace(-pi / 2, pi / 2, 70, endpoint=False)
    right = np.column_stack((x2 + radius * np.cos(theta), radius + radius * np.sin(theta)))
    top = np.column_stack((np.linspace(x2, x1, 85, endpoint=False), np.full(85, 2 * radius)))
    theta += pi
    left = np.column_stack((x1 + radius * np.cos(theta), radius + radius * np.sin(theta)))
    return np.vstack((bottom, right, top, left))


def make_track():
    line = centerline()
    tangent = np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0)
    left = tangent[:, [1, 0]] * [-1, 1] / np.linalg.norm(tangent, axis=1)[:, None]
    cones = []
    for i in range(0, len(line), 7):
        for label, sign in [('blue', 1), ('yellow', -1)]:
            x, y = line[i] + sign * 2.1 * left[i]
            if not 3 < x < 7 or abs(y) > 3:
                cones.append((label, float(x), float(y)))
    return cones + [('big_orange', 5.0, y) for y in (-2.1, 2.1)]


def prepare(args):
    args.config.mkdir(parents=True, exist_ok=False)
    focal = args.width / (2 * tan(radians(args.fov) / 2))
    camera = Camera(args.width, args.height, focal, focal, (args.width - 1) / 2, (args.height - 1) / 2,
                    baseline=0.12, mount_height=args.mount_height, pitch_deg=args.pitch,
                    forward=args.forward, left=0.06)
    capture = [{
        'ImageType': 0, 'Width': camera.width, 'Height': camera.height, 'FOV_Degrees': args.fov,
        'MotionBlurAmount': 0, 'AutoExposureSpeed': 20,
    }]
    vehicle = {
        'AllowAPIAlways': True, 'EnableCollisions': True, 'X': 0, 'Y': 0, 'Z': 0,
        'Cameras': {'rgb_' + label: {
            'CaptureSettings': capture, 'X': camera.forward, 'Y': sign * camera.baseline / 2,
            'Z': camera.mount_height, 'Pitch': camera.pitch_deg, 'Roll': 0, 'Yaw': 0,
        } for label, sign in [('left', 1), ('right', -1)]},
        'Sensors': {name: {'SensorType': number, 'Enabled': name == 'Imu' and args.imu}
                    for name, number in [('Imu', 2), ('Gps', 3), ('Gss', 7)]},
    }
    if args.lidar:
        vehicle['Sensors'][LIDAR_NAME] = LIDAR_SETTINGS
    settings = {'SettingsVersion': 1.2, 'RpcEnabled': True, 'LocalHostIp': '127.0.0.1',
                'ApiServerPort': args.port, 'ViewMode': 'SpringArmChase' if args.show_window else 'NoDisplay',
                'PawnPaths': {'DefaultCar': {'PawnBP': "Class'/AirSim/VehicleAdv/Cars/AdsDv/AdsDv_Pawn.AdsDv_Pawn_C'"}},
                'Vehicles': {VEHICLE: vehicle}}
    (args.config / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    (args.config / 'camera.json').write_text(json.dumps(asdict(camera), indent=2), encoding='utf-8')
    with (args.config / 'track.csv').open('w', newline='', encoding='ascii') as stream:
        writer = csv.writer(stream)
        writer.writerow(('tag', 'x', 'y', 'direction', 'x_variance', 'y_variance', 'xy_covariance'))
        cones = fixture(args.mission).cones if args.mission is not None else make_track()
        for label, x, y in cones:
            writer.writerow((label, x, y, 0, 0, 0, 0))
    print(f'FSDS settings and track saved to {args.config}')


def yaw_from_quaternion(q):
    x, y, z, w = (q[item] for item in (b'x_val', b'y_val', b'z_val', b'w_val'))
    return atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def position_and_yaw(state):
    kinematics = state[b'kinematics_estimated']
    p = kinematics[b'position']
    return np.array([p[b'x_val'], p[b'y_val'], yaw_from_quaternion(kinematics[b'orientation'])])


def vehicle_pose_from_image(response, camera):
    """Recover the scoring pose at the RGB exposure, in the FSDS ENU frame."""
    q = response[b'camera_orientation']
    world_from_camera = Rotation.from_quat([q[key] for key in (b'x_val', b'y_val', b'z_val', b'w_val')])
    world_from_vehicle = (world_from_camera * Rotation.from_euler('y', -camera.pitch_deg, degrees=True)).as_matrix()
    p = response[b'camera_position']
    camera_origin = np.array([p[key] for key in (b'x_val', b'y_val', b'z_val')])
    vehicle_origin = camera_origin - world_from_vehicle @ [camera.forward, camera.left, camera.mount_height]
    yaw = atan2(world_from_vehicle[1, 0], world_from_vehicle[0, 0])
    return np.array([vehicle_origin[0], vehicle_origin[1], yaw])


def pursuit(line, pose, speed, target_speed, steering_sign):
    offset = line - pose[:2]
    nearest = int(np.argmin(np.linalg.norm(offset, axis=1)))
    target = offset[(nearest + 10) % len(line)]
    side = target @ [-sin(pose[2]), cos(pose[2])]
    steer = steering_sign * atan2(2 * 1.6 * side, float(target @ target)) / 0.48
    error = target_speed - speed
    return np.clip(0.12 + 0.14 * error, 0, 0.39), np.clip(steer, -0.55, 0.55), np.clip(-0.2 * error, 0, 0.3)


def referee_cones(state):
    origin = state[b'initial_position']
    colors = {0: 'yellow', 1: 'blue', 2: 'large_orange', 3: 'orange'}
    cones = [(colors[cone[b'color']], (cone[b'x'] - origin[b'x']) / 100, -(cone[b'y'] - origin[b'y']) / 100)
             for cone in state[b'cones'] if cone[b'color'] in colors]
    return cones, np.array([origin[b'x'], -origin[b'y']]) / 100


def project_labels(camera, known_cones, pose):
    car_to_camera = np.linalg.inv(camera.vehicle_from_camera)
    inverse_pose = np.linalg.inv(transform_xy(*pose))
    labels = []
    for label, x, y in known_cones:
        forward, left = (inverse_pose @ [x, y, 1])[:2]
        if not 1.3 < forward < 32:
            continue
        radius, cone_height = (0.14, 0.50) if label == 'large_orange' else (0.11, 0.325)
        outline = [[forward + dx, left + dy, 0.0, 1.0]
                   for dx in (-radius, radius) for dy in (-radius, radius)]
        outline.append([forward, left, cone_height, 1.0])
        camera_pts = (np.array(outline) @ car_to_camera.T)[:, :3]
        projected = camera_pts @ camera.intrinsics.T
        u, v = (projected[:, :2] / projected[:, 2, None]).T
        xyxy = [float(u.min()), float(v.min()), float(u.max()), float(v.max())]
        if (xyxy[0] < 1 or xyxy[1] < 1 or xyxy[2] > camera.width - 2
                or xyxy[3] > camera.height - 2 or xyxy[3] - xyxy[1] < 5):
            continue
        labels.append({'label': label, 'xyxy': xyxy, 'position': [float(forward), float(left)]})
    return labels


def record(args):
    camera = Camera(**json.loads((args.config / 'camera.json').read_text(encoding='utf-8')))
    physical_mount = camera
    client = FSDS(args.port)
    try:
        if not client.call('ping'):
            raise ConnectionError('FSDS did not respond to ping.')
        loaded = json.loads(client.call('getSettingsString'))
        active = loaded.get('Vehicles', {}).get(VEHICLE, {}).get('Cameras', {})
        if not {'rgb_left', 'rgb_right'}.issubset(active):
            raise RuntimeError('FSDS did not load the generated settings.json.')
        referee = client.call('getRefereeState')
        known, world_origin = referee_cones(referee)
        if args.drive and len(known) != len(make_track()):
            raise RuntimeError('The generated custom track must be loaded for automatic reference driving.')
        if args.drive:
            # Calibrate the static camera-to-road height while the car is parked.
            sleep(1)
            images = [cv2.imdecode(np.array(response[b'image_data_uint8'], dtype=np.uint8)
                                   if isinstance(response[b'image_data_uint8'], list)
                                   else np.frombuffer(response[b'image_data_uint8'], dtype=np.uint8), cv2.IMREAD_COLOR)
                      for response in client.read_cameras()]
            camera = replace(camera, mount_height=ground_height_from_pair(camera, *images))
        print(f'Referee exported {len(known)} track cones.', flush=True)
        args.out.mkdir(parents=True, exist_ok=False)
        for folder in ('left', 'right', 'evaluation'):
            (args.out / folder).mkdir()
        evaluate_cones = bool(known)
        metadata = {'source': 'FSDS v2.2.0 ADS-DV', 'camera': asdict(camera), 'fps': args.fps,
                    'label_source': 'projected FSDS cone geometry, unoccluded approximation' if evaluate_cones else None,
                    'reference_shape': 'stadium', 'target_speed_m_s': args.speed,
                    'mount_height_source': 'parked stereo calibration' if args.drive else 'configured',
                    'track_origin': world_origin.tolist(),
                    'control_source': 'reference centerline pure pursuit' if args.drive else 'manual'}
        (args.out / 'sequence.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        if args.drive:
            client.call('enableApiControl', True, VEHICLE)
        try:
            capture(args, camera, physical_mount, client, known, centerline() - world_origin)
        finally:
            if args.drive:
                client.controls(0, 0, 1)
                client.call('enableApiControl', False, VEHICLE)
    finally:
        client.connection.close()


def recalibrate_recording(args):
    """Recompute derived calibration and evaluation files for an existing custom-track capture."""
    cv2.setNumThreads(4)
    metadata_path = args.sequence / 'sequence.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    camera = Camera(**metadata['camera'])
    height = ground_height_from_pair(camera, *(read_bgr(args.sequence / side / '000000.png')
                                               for side in ('left', 'right')))
    camera = replace(camera, mount_height=height)
    metadata['camera'] = asdict(camera)
    metadata['mount_height_source'] = 'parked stereo calibration'
    origin_x, origin_y = metadata.get('track_origin', (0, 0))
    with (args.config / 'track.csv').open(newline='', encoding='ascii') as stream:
        known = [(row['tag'].replace('big_orange', 'large_orange'),
                  float(row['x']) - origin_x, float(row['y']) - origin_y)
                 for row in csv.DictReader(stream)]
    eval_dir = args.sequence / 'evaluation'
    temporary = eval_dir / 'cones.jsonl.tmp'
    with ((eval_dir / 'poses.csv').open(newline='', encoding='utf-8') as poses,
          temporary.open('w', encoding='utf-8') as annotations):
        for row in csv.DictReader(poses):
            pose = [float(row[k]) for k in ('x_m', 'y_m', 'yaw_rad')]
            annotations.write(json.dumps({'frame': int(row['frame']), 'cones': project_labels(camera, known, pose)}) + '\n')
    temporary.replace(eval_dir / 'cones.jsonl')
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Calibrated camera-to-road height {height:.3f} m and rebuilt scoring labels.')


def capture(args, camera, physical_mount, client, known, line):
    cv2.setNumThreads(2)
    first_stamp = last_stamp = None
    with ((args.out / 'frames.csv').open('w', newline='', encoding='utf-8') as manifest,
          (args.out / 'evaluation/poses.csv').open('w', newline='', encoding='utf-8') as poses,
          (args.out / 'evaluation/cones.jsonl').open('w', encoding='utf-8') as annotations):
        frames = csv.writer(manifest)
        frames.writerow(('frame', 't_s', 'left', 'right', 'stereo_delta_ms'))
        truth = csv.writer(poses)
        truth.writerow(('frame', 'x_m', 'y_m', 'yaw_rad'))
        frame = 0
        while frame < args.frames:
            start = monotonic()
            previous = client.call('getCarState', VEHICLE)
            if args.drive:
                control = pursuit(line, position_and_yaw(previous), previous[b'speed'], args.speed, args.steering_sign)
                client.controls(*control)
            left, right = client.read_cameras()
            stamp = left[b'time_stamp']
            difference = abs(stamp - right[b'time_stamp']) / 1e9
            if difference > 0.006:
                raise RuntimeError(f'RGB pair is out of sync by {difference * 1000:.2f} ms.')
            if last_stamp is not None and stamp <= last_stamp:
                raise RuntimeError('The simulator stopped producing increasing RGB timestamps.')
            for response, directory in [(left, 'left'), (right, 'right')]:
                if (response[b'width'], response[b'height']) != (camera.width, camera.height):
                    raise RuntimeError(f'Invalid FSDS {directory} image: {response.get(b"message")!r}')
            first_stamp = stamp if first_stamp is None else first_stamp
            last_stamp = stamp
            left_path, right_path = (f'{which}/{frame:06d}.png' for which in ('left', 'right'))
            for response, path in [(left, left_path), (right, right_path)]:
                (args.out / path).write_bytes(bytes(response[b'image_data_uint8']))
            pose = vehicle_pose_from_image(left, physical_mount)
            truth.writerow((frame, *pose.tolist()))
            if known:
                annotations.write(json.dumps({'frame': frame, 'cones': project_labels(camera, known, pose)}) + '\n')
            frames.writerow((frame, (stamp - first_stamp) / 1e9, left_path, right_path,
                             difference * 1000))
            frame += 1
            if frame % 100 == 0:
                print(f'Recorded {frame}/{args.frames} stereo frames.', flush=True)
            sleep(max(0, 1 / args.fps - (monotonic() - start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    setup = commands.add_parser('prepare')
    setup.add_argument('--config', type=Path, required=True)
    setup.add_argument('--width', type=int, default=960)
    setup.add_argument('--height', type=int, default=540)
    setup.add_argument('--fov', type=float, default=88)
    setup.add_argument('--mount-height', type=float, default=0.85)
    setup.add_argument('--forward', type=float, default=1.45)
    setup.add_argument('--pitch', type=float, default=0)
    setup.add_argument('--show-window', action='store_true')
    setup.add_argument('--imu', action='store_true', help='Enable simulated raw gyro and accelerometer streams.')
    setup.add_argument('--lidar', action='store_true', help='Enable the simulated LiDAR sensor.')
    setup.add_argument('--mission', choices=EVENTS)
    run = commands.add_parser('record')
    run.add_argument('--config', type=Path, required=True)
    run.add_argument('--out', type=Path, required=True)
    run.add_argument('--fps', type=float, default=15)
    run.add_argument('--frames', type=int, default=380)
    run.add_argument('--drive', action='store_true')
    run.add_argument('--speed', type=float, default=4.0)
    run.add_argument('--steering-sign', type=int, choices=(-1, 1), default=-1)
    recalibrate = commands.add_parser('calibrate')
    recalibrate.add_argument('--config', type=Path, required=True)
    recalibrate.add_argument('--sequence', type=Path, required=True)
    for command in (setup, run):
        command.add_argument('--port', type=int, default=41451)
    args = parser.parse_args()
    if args.command == 'record' and (args.frames < 1 or args.fps <= 0 or not 0 < args.speed <= 8):
        parser.error('Require positive frames and FPS, and target speed in (0, 8] m/s.')
    {'prepare': prepare, 'record': record, 'calibrate': recalibrate_recording}[args.command](args)


if __name__ == '__main__':
    main()
