"""Provide time-matched stock Gen3 poses to the FSDS camera controller."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from threading import Condition, Thread
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Rotation

from vision_geometry import transform_xy
from windows_scheduling import prefer_responsive_scheduling
from zed_fsds_stream import OPTICAL_FROM_BODY, Sender, sdk_reprojection
from zed_fsds_sdk import check_calibration, load_sdk


EVENT_PREFIX = 'FSDS_ZED '
MAX_INERTIAL_ONLY_NS = 350_000_000


def report(message):
    print(EVENT_PREFIX + json.dumps(message, separators=(',', ':')), flush=True)


def receive(vendor, optics, port):
    prefer_responsive_scheduling()
    sl, handles = load_sdk(vendor)
    camera = sl.Camera()
    init = sl.InitParameters()
    init.set_from_stream('127.0.0.1', port)
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Z_UP_X_FWD
    init.coordinate_units = sl.UNIT.METER
    init.depth_mode = sl.DEPTH_MODE.NONE
    init.camera_disable_self_calib = True
    init.open_timeout_sec = 12
    status = camera.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f'ZED live open returned {status}.')
    try:
        calibration = {**optics['left'], 'width': optics['width'], 'height': optics['height'],
                       'baseline': optics['baseline_m']}
        reported = check_calibration(camera, calibration, optics=optics)
        params = sl.PositionalTrackingParameters()
        params.mode = sl.POSITIONAL_TRACKING_MODE.GEN_3
        params.enable_imu_fusion = True
        params.enable_area_memory = False
        params.enable_pose_smoothing = False
        params.set_gravity_as_origin = True
        status = camera.enable_positional_tracking(params)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f'Enabling live Gen3 returned {status}.')
        report({'ready': {**reported, 'version': sl.Camera.get_sdk_version(), 'mode': 'GEN_3',
                          'area_memory': False, 'compute_preference': str(params.compute_preference),
                          'imu_fusion': camera.get_positional_tracking_parameters().enable_imu_fusion}})
        pose, runtime = sl.Pose(), sl.RuntimeParameters()
        last_frame = None
        while True:
            status = camera.grab(runtime)
            if status == sl.ERROR_CODE.CAMERA_NOT_INITIALIZED:
                break
            if status != sl.ERROR_CODE.SUCCESS:
                sleep(0.003)
                continue
            frame = camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
            if frame == last_frame:
                continue
            last_frame = frame
            state = camera.get_position(pose, sl.REFERENCE_FRAME.WORLD)
            tracking = camera.get_positional_tracking_status()
            report({'frame': frame, 'pose': pose.timestamp.get_nanoseconds(), 'state': str(state),
                    'odometry': str(tracking.odometry_status), 'fusion': str(tracking.tracking_fusion_status),
                    'confidence': pose.pose_confidence, 'xyz': pose.get_translation().get().tolist(),
                    'quat': pose.get_orientation().get().tolist()})
    finally:
        camera.close()
        for handle in handles:
            handle.close()


class LiveZedOdometry:
    """Send observations before cone processing and consume the corresponding SDK pose."""

    def __init__(self, vendor, profile, port, physical, imu, out):
        self.imu = imu
        self.out = out
        self.profile = profile.resolve()
        optics = json.loads(self.profile.read_text(encoding='utf-8'))
        self.maps = sdk_reprojection(asdict(physical), optics)
        self.body_from_camera = np.eye(4)
        lever = np.array([physical.forward, physical.left, physical.mount_height])
        self.body_from_camera[:3, 3] = lever
        self.body_from_camera[:3, :3] = Rotation.from_euler('y', -physical.pitch_deg, degrees=True).as_matrix()
        if abs(physical.pitch_deg) > 1e-6:
            raise ValueError('The live bridge requires the FSDS parallel horizontal camera mounting.')
        self.camera_from_body = np.linalg.inv(self.body_from_camera)
        with imu.lock:
            self.bias = np.median([sample.gyro for sample in imu.samples], axis=0)
        self.orientation = Rotation.identity()
        self.last_imu = None
        self.frame_packet = (1., 0., 0., 0., 0., -9.80665, 0.)
        self.condition = Condition()
        self.received = {}
        self.ready = None
        self.initial_pose = None
        self.last_pose = None
        self.last_pose_stamp = None
        self.speed = 0.
        self.samples_sent = 0
        self.frames_sent = 0
        self.processed = Counter()
        self.startup_pose = None
        self.last_visual_stamp = None
        self.last_capture = 0
        self.submitted_at = 0.
        self.latencies_ms = []
        self.receiver = None
        self.reader = None
        self.sender = Sender(vendor / 'sender/sl_zed64.dll', optics['width'], optics['height'], port,
                             optics['serial'], OPTICAL_FROM_BODY.apply(-lever))
        try:
            self.receiver = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), '--vendor', str(vendor),
                 '--optics', str(self.profile), '--port', str(port)], stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, encoding='utf-8', errors='replace', bufsize=1)
            self.reader = Thread(target=self._read, name='zed-live-poses', daemon=True)
            self.reader.start()
        except BaseException:
            self.close()
            raise

    def _read(self):
        with (self.out / 'zed_receiver.log').open('w', encoding='utf-8') as stream, \
                (self.out / 'zed_poses.jsonl').open('w', encoding='utf-8') as poses:
            for line in self.receiver.stdout:
                if not line.startswith(EVENT_PREFIX):
                    stream.write(line)
                    stream.flush()
                    continue
                payload = line[len(EVENT_PREFIX):]
                packet = json.loads(payload)
                poses.write(payload)
                with self.condition:
                    if 'ready' in packet:
                        self.ready = packet['ready']
                    else:
                        self.received[packet['frame']] = packet
                        if len(self.received) > 24:
                            self.received.pop(next(iter(self.received)))
                    self.condition.notify_all()
        with self.condition:
            self.condition.notify_all()

    def submit(self, left, right, stamp):
        if self.receiver.poll() is not None:
            raise RuntimeError('The live Gen3 receiver exited. See zed_receiver.log.')
        self.submitted_at = monotonic()
        start = self.last_imu.stamp if self.last_imu is not None else stamp - 240_000_000
        samples = self.imu.interval(start, stamp + 12_000_000)
        packet = self.frame_packet
        for sample in samples:
            if self.last_imu is not None:
                dt = (sample.stamp - self.last_imu.stamp) / 1e9
                if dt <= 0:
                    continue
                omega = 0.5 * (np.asarray(sample.gyro) + self.last_imu.gyro) - self.bias
                self.orientation = self.orientation * Rotation.from_rotvec(omega * dt)
            self.last_imu = sample
            acceleration = np.asarray(sample.acceleration) - 2 * self.orientation.inv().apply([0., 0., -9.80665])
            optical_acceleration = OPTICAL_FROM_BODY.apply(acceleration)
            optical_gyro = np.rad2deg(OPTICAL_FROM_BODY.apply(sample.gyro))
            self.sender.send_imu(sample.stamp, optical_gyro, optical_acceleration)
            self.samples_sent += 1
            if sample.stamp <= stamp:
                attitude = OPTICAL_FROM_BODY * self.orientation * OPTICAL_FROM_BODY.inv()
                packet = (*attitude.as_quat()[[3, 0, 1, 2]], *optical_acceleration)
        self.frame_packet = packet
        if self.sender.send((left, right), stamp, packet, self.maps) == 0:
            self.frames_sent += 1

    @staticmethod
    def _usable(packet):
        return (packet is not None and packet['state'] == 'OK' and packet['fusion'] != 'UNAVAILABLE'
                and (packet['confidence'] > 0 or packet['fusion'] == 'INERTIAL')
                and abs(packet['frame'] - packet['pose']) <= 1_000_000)

    def warm_up(self, inputs):
        deadline = monotonic() + 17
        while monotonic() < deadline:
            left_info, right_info, left, right = inputs.read()
            stamp = left_info[b'time_stamp']
            if stamp > self.last_capture and abs(stamp - right_info[b'time_stamp']) <= 6_000_000:
                self.submit(left, right, stamp)
                self.last_capture = stamp
            with self.condition:
                ready = next((packet for packet in reversed(self.received.values())
                              if self._usable(packet) and packet['fusion'] == 'VISUAL INERTIAL'), None)
                if ready is not None:
                    self.startup_pose = ready
                    self.last_visual_stamp = ready['frame']
                    print(f'Online Gen3 ready with {self.samples_sent} raw IMU samples and stock calibration.', flush=True)
                    return
            sleep(0.03)
        raise RuntimeError('Online Gen3 did not reach VISUAL INERTIAL while parked. See zed_receiver.log.')

    def pose_for_frame(self, stamp):
        deadline = monotonic() + 0.065
        with self.condition:
            while stamp not in self.received and self.receiver.poll() is None:
                remain = deadline - monotonic()
                if remain <= 0:
                    break
                self.condition.wait(remain)
            packet = self.received.get(stamp)
        if not self._usable(packet):
            if self.initial_pose is None and self._usable(self.startup_pose):
                # The parked bootstrap provides a known stationary pose if the next RGB pair is identical.
                packet = self.startup_pose
                state = 'zed_startup_hold'
                self.processed['STARTUP_HOLD'] += 1
            else:
                self.processed['NO_MATCHING_POSE' if packet is None else 'REJECTED ' + packet['fusion']] += 1
                return None, 'zed_no_pose', None
        else:
            if packet['fusion'] == 'INERTIAL':
                if stamp - self.last_visual_stamp >= MAX_INERTIAL_ONLY_NS:
                    self.processed['INERTIAL_ONLY_TIMEOUT'] += 1
                    return None, 'zed_inertial_timeout', None
            else:
                self.last_visual_stamp = stamp
            state = 'zed_' + packet['fusion'].lower().replace(' ', '_')
            self.processed[packet['fusion']] += 1
            self.latencies_ms.append((monotonic() - self.submitted_at) * 1000)
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(packet['quat']).as_matrix()
        pose[:3, 3] = packet['xyz']
        if self.initial_pose is None:
            self.initial_pose = np.linalg.inv(pose)
        body = self.body_from_camera @ self.initial_pose @ pose @ self.camera_from_body
        planar = transform_xy(*body[:2, 3], np.arctan2(body[1, 0], body[0, 0]))
        motion = np.eye(3) if self.last_pose is None else np.linalg.inv(self.last_pose) @ planar
        if self.last_pose_stamp is not None and stamp > self.last_pose_stamp:
            speed = float(np.linalg.norm(motion[:2, 2]) / ((stamp - self.last_pose_stamp) / 1e9))
            if speed < 8:
                self.speed = 0.75 * self.speed + 0.25 * speed
        self.last_pose, self.last_pose_stamp = planar, stamp
        return planar, state, motion

    def summary(self):
        return {**(self.ready or {}), 'control_fusion_states': dict(self.processed),
                'stereo_packets_sent': self.frames_sent, 'native_imu_samples_sent': self.samples_sent,
                'pose_ready_and_cones_ms_p95': float(np.percentile(self.latencies_ms, 95)) if self.latencies_ms else None}

    def close(self):
        self.sender.close()
        if self.receiver is not None:
            try:
                self.receiver.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.receiver.terminate()
                self.receiver.wait(timeout=3)
        if self.reader is not None:
            self.reader.join(timeout=2)
        if self.receiver is not None:
            self.receiver.stdout.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vendor', type=Path, required=True)
    parser.add_argument('--optics', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    receive(args.vendor.resolve(), json.loads(args.optics.read_text(encoding='utf-8')), args.port)
