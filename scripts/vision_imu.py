"""Raw FSDS IMU capture and planar visual-inertial cone odometry."""

from dataclasses import dataclass
import csv
from math import cos, sin
from socket import SHUT_RDWR
from threading import Event, Lock, Thread
from time import perf_counter, sleep

import numpy as np

from record_fsds_rgb import FSDS, VEHICLE
from vision_geometry import pose_xy, transform_xy
from vision_loop import ConeOdometry


@dataclass(frozen=True)
class ImuSample:
    stamp: int
    gyro: tuple
    acceleration: tuple


class RawImu:
    """Use a separate RPC socket so camera processing does not stop IMU sampling."""

    def __init__(self, port, rate_hz=100):
        self.client = FSDS(port)
        self.stopped = Event()
        self.lock = Lock()
        self.samples = []
        self.failure = None
        self.period = 1 / rate_hz
        # Python's Windows sleep can pace short intervals more precisely than Event.wait().
        self.wait = sleep if rate_hz > 100 else self.stopped.wait
        self.thread = Thread(target=self._poll, name='fsds-raw-imu', daemon=True)

    @staticmethod
    def _vector(value):
        return tuple(float(value[axis]) for axis in (b'x_val', b'y_val', b'z_val'))

    def start(self):
        self.thread.start()

    def _poll(self):
        try:
            while not self.stopped.is_set():
                start = perf_counter()
                imu = self.client.call('getImuData', 'Imu', VEHICLE)
                sample = ImuSample(int(imu[b'time_stamp']), self._vector(imu[b'angular_velocity']),
                                   self._vector(imu[b'linear_acceleration']))
                with self.lock:
                    if not self.samples or sample.stamp > self.samples[-1].stamp:
                        self.samples.append(sample)
                self.wait(max(0, self.period - (perf_counter() - start)))
        except (ConnectionError, OSError, RuntimeError, KeyError, TypeError) as error:
            if not self.stopped.is_set():
                self.failure = error

    def close(self):
        if self.stopped.is_set():
            return
        self.stopped.set()
        try:
            self.client.connection.shutdown(SHUT_RDWR)
        except OSError:
            pass
        self.thread.join(timeout=3)
        self.client.connection.close()

    def calibrate(self):
        with self.lock:
            stationary = tuple(self.samples)
        if len(stationary) < 20 or self.failure is not None:
            raise RuntimeError(f'Insufficient stationary IMU data: {len(stationary)} samples, {self.failure}')
        bias_gyro_z = float(np.median([sample.gyro[2] for sample in stationary]))
        bias_forward = float(np.median([sample.acceleration[0] for sample in stationary]))
        return bias_gyro_z, bias_forward

    def interval(self, begin, end):
        """The last sample before the interval and all subsequent causal samples."""
        with self.lock:
            result = []
            for sample in reversed(self.samples):
                if sample.stamp > end:
                    continue
                result.append(sample)
                if sample.stamp <= begin:
                    break
        return result[::-1]

    def export(self, path):
        with self.lock:
            samples = tuple(self.samples)
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(('stamp_ns', 'gx_rad_s', 'gy_rad_s', 'gz_rad_s', 'ax_m_s2', 'ay_m_s2', 'az_m_s2'))
            writer.writerows((sample.stamp, *sample.gyro, *sample.acceleration) for sample in samples)
        elapsed = (samples[-1].stamp - samples[0].stamp) / 1e9 if len(samples) > 1 else 0
        return {'samples': len(samples), 'mean_unique_hz': (len(samples) - 1) / elapsed if elapsed else 0,
                'reader_error': None if self.failure is None else str(self.failure)}


class InertialConeOdometry:
    """Use the raw yaw rate and forward acceleration between stereo updates."""

    def __init__(self, source, gyro_bias, acceleration_bias):
        self.source = source
        self.gyro_bias = gyro_bias
        self.acceleration_bias = acceleration_bias
        self.visual = ConeOdometry()
        self.pose = np.eye(3)
        self.stamp = None
        self.last_visual = None
        self.speed = 0.0
        self.maximum_inertial_bridge_s = 1.5
        self.unavailable_intervals = 0
        self.yaw_samples = []

    def preintegrate(self, start, end):
        readings = self.source.interval(start, end)
        if len(readings) < 2 or end - readings[-1].stamp > 80_000_000:
            return None
        sample_t = [(sample.stamp - start) / 1e9 for sample in readings]
        dt = (end - start) / 1e9
        timeline = np.r_[0, [sample for sample in sample_t if 0 < sample < dt], dt]
        gyro = np.interp(timeline, sample_t, [sample.gyro[2] - self.gyro_bias for sample in readings])
        accel = np.interp(timeline, sample_t,
                          [np.clip(sample.acceleration[0] - self.acceleration_bias, -8, 6) for sample in readings])
        return float(np.trapezoid(gyro, timeline)), float(np.trapezoid(accel, timeline))

    def step(self, raw, cones, stamp):
        if self.stamp is None:
            self.stamp = self.last_visual = stamp
            self.visual.observe(raw, cones)
            return self.pose.copy(), 'origin', np.eye(3)
        previous_stamp, self.stamp = self.stamp, stamp
        dt = (stamp - previous_stamp) / 1e9
        preintegrated = self.preintegrate(previous_stamp, stamp)
        if preintegrated is None:
            self.unavailable_intervals += 1
            motion, state = self.visual.observe(raw, cones)
            if motion is None:
                return None, 'lost', None
            self.pose = self.pose @ motion
            self.speed = float(np.clip(motion[0, 2] / dt, 0, 8))
            self.last_visual = stamp
            return self.pose.copy(), state, motion

        imu_yaw, acceleration_increment = preintegrated
        predicted_speed = float(np.clip(self.speed + acceleration_increment, 0, 8))
        expected_forward = (self.speed + predicted_speed) * dt / 2
        prior = transform_xy(expected_forward * cos(imu_yaw / 2), expected_forward * sin(imu_yaw / 2), imu_yaw)
        visual, visual_state = self.visual.observe(raw, cones, prior)
        distance, yaw, speed = expected_forward, imu_yaw, predicted_speed
        state = 'imu_bridge'
        vision_yaw = None
        if visual is not None:
            vision_x, vision_y, vision_yaw = pose_xy(visual)
            yaw_good = abs(vision_yaw - imu_yaw) <= max(0.075, 0.5 * dt)
            distance_good = (-0.035 <= vision_x <= 8 * dt and abs(vision_y) <= 0.32
                             and abs(vision_x - expected_forward) <= max(0.19, expected_forward * 0.58))
            if yaw_good:
                yaw = 0.96 * imu_yaw + 0.04 * vision_yaw
            if yaw_good and distance_good:
                gain = 0.66 if visual_state in ('cones', 'fused') else 0.50
                distance = max(0, expected_forward * (1 - gain) + gain * vision_x)
                speed = 0.75 * predicted_speed + 0.25 * float(np.clip(vision_x / dt, 0, 8))
                self.last_visual = stamp
                state = 'vision_imu'
        self.yaw_samples.append((stamp, imu_yaw, vision_yaw))
        motion = transform_xy(distance * cos(yaw / 2), distance * sin(yaw / 2), yaw)
        self.pose = self.pose @ motion
        self.speed = speed
        if state == 'imu_bridge' and (stamp - self.last_visual) / 1e9 > self.maximum_inertial_bridge_s:
            return None, 'lost', motion
        return self.pose.copy(), state, motion
