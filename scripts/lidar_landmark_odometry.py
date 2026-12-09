"""Planar scan-to-map registration on LiDAR returns above the road."""

from collections import deque
from math import atan2
from socket import SHUT_RDWR
from threading import Event, Lock, Thread
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from vision_geometry import fit_rigid_xy, transform_xy
from vision_lidar import LIDAR_MOUNT


class RawLidar:
    """Keep collecting unique sensor scans while the RGB pipeline is busy."""

    def __init__(self, client):
        self.client = client
        self.queue = deque(maxlen=64)
        self.lock = Lock()
        self.stop = Event()
        self.last_stamp = 0
        self.failure = None
        self.thread = Thread(target=self.poll, name='fsds-raw-lidar', daemon=True)

    def poll(self):
        try:
            while not self.stop.is_set():
                begin = perf_counter()
                item = self.client.read_lidar()
                if item[0] > self.last_stamp:
                    self.last_stamp = item[0]
                    with self.lock:
                        self.queue.append(item)
                self.stop.wait(max(0., 0.045 - (perf_counter() - begin)))
        except (OSError, RuntimeError, KeyError, ValueError) as error:
            if not self.stop.is_set():
                self.failure = error

    def take_until(self, stamp):
        scans = []
        with self.lock:
            while self.queue and self.queue[0][0] <= stamp:
                scans.append(self.queue.popleft())
        return scans

    def close(self):
        self.stop.set()
        try:
            self.client.connection.shutdown(SHUT_RDWR)
        except OSError:
            pass
        self.thread.join(timeout=3)
        self.client.connection.close()


class LidarLandmarkOdometry:
    """Build a landmark map online, with IMU yaw as a registration prior."""

    def __init__(self, height_adjustment):
        self.mount = np.asarray(LIDAR_MOUNT) + [0., 0., height_adjustment]
        self.pose = np.eye(3)
        self.landmarks = np.empty((0, 2))
        self.observations = np.empty(0, dtype=int)
        self.stamp = None
        self.last_match = None
        self.last_matched_pose = np.eye(3)
        self.speed = 0.
        self.scans = self.matches = 0
        self.return_counts = []
        self.residuals = []
        self.point_count = 0
        self.inliers = 0
        self.recovered_scans = 0

    def extract(self, points):
        distance = np.linalg.norm(points[:, :2], axis=1)
        z = points[:, 2] + self.mount[2]
        hits = points[(distance > 0.7) & (distance < 22.) & (z > 0.075) & (z < 0.59)]
        if len(hits) < 2:
            return np.empty((0, 2))
        xy = hits[:, :2]
        pairs = cKDTree(xy).query_pairs(0.20, output_type='ndarray')
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xy), len(xy)))
        count, labels = connected_components(graph, directed=False)
        sizes = np.bincount(labels)
        centers = []
        for group in np.flatnonzero((sizes >= 3) & (sizes <= 180)):
            hit = hits[labels == group]
            if np.ptp(hit[:, 0]) > 0.32 or np.ptp(hit[:, 1]) > 0.32 or np.ptp(hit[:, 2]) < 0.02:
                continue
            middle = np.median(hit[:, :2], axis=0)
            center = middle + 0.065 * middle / np.linalg.norm(middle)
            centers.append(center + self.mount[:2])
        return np.asarray(centers).reshape(-1, 2)

    @staticmethod
    def project(points, pose):
        return points @ pose[:2, :2].T + pose[:2, 2]

    @staticmethod
    def unique_matches(tree, points, threshold):
        distance, index = tree.query(points, distance_upper_bound=threshold)
        candidates = np.flatnonzero(np.isfinite(distance))
        candidates = candidates[np.argsort(distance[candidates])]
        _, first = np.unique(index[candidates], return_index=True)
        matched = candidates[first]
        return matched, index[matched], distance[matched]

    def solve(self, points, prior):
        tree = cKDTree(self.landmarks)
        pose = prior
        for limit in (0.60, 0.40, 0.27):
            indices, landmarks, _ = self.unique_matches(tree, self.project(points, pose), limit)
            if len(indices) < 4 or np.linalg.norm(np.ptp(points[indices], axis=0)) < 2.0:
                return None
            rotation, translation = fit_rigid_xy(points[indices], self.landmarks[landmarks])
            pose = np.eye(3)
            pose[:2, :2], pose[:2, 2] = rotation, translation
        difference = np.linalg.inv(prior) @ pose
        if np.linalg.norm(difference[:2, 2]) > 0.60 or abs(atan2(difference[1, 0], difference[0, 0])) > 0.13:
            return None
        _, _, error = self.unique_matches(tree, self.project(points, pose), 0.26)
        if len(error) < 4 or np.median(error) > 0.16:
            return None
        return pose, len(error), float(np.median(error))

    def extend(self, points):
        world = self.project(points, self.pose)
        distance, nearest = cKDTree(self.landmarks).query(world)
        for target, point in zip(nearest[distance < 0.22], world[distance < 0.22]):
            self.observations[target] += 1
            gain = 0.35 / self.observations[target] if self.observations[target] < 9 else 0.
            self.landmarks[target] += gain * (point - self.landmarks[target])
        new = world[distance > 0.55]
        self.landmarks = np.vstack((self.landmarks, new))
        self.observations = np.r_[self.observations, np.ones(len(new), dtype=int)]

    @staticmethod
    def yaw_between(inertial, begin, end):
        measurement = inertial.preintegrate(begin, end) if end > begin else None
        return measurement[0] if measurement is not None else 0.

    def step(self, scan, camera_stamp, inertial, visual_prior=None):
        if scan is None or not 0 <= camera_stamp - scan[0] <= 180_000_000:
            return None
        stamp, raw = scan
        if self.stamp is None or stamp > self.stamp:
            points = self.extract(raw)
            self.point_count = len(points)
            self.return_counts.append(len(points))
            self.scans += 1
            if self.stamp is None:
                if len(points) < 5:
                    return None
                self.stamp = self.last_match = stamp
                self.landmarks = points.copy()
                self.observations = np.ones(len(points), dtype=int)
            else:
                dt = (stamp - self.stamp) / 1e9
                advance = inertial.preintegrate(self.stamp, stamp)
                yaw, velocity_change = advance if advance is not None else (0., 0.)
                predicted_speed = float(np.clip(self.speed + velocity_change, 0., 7.))
                displacement = (self.speed + predicted_speed) * dt / 2
                before = self.pose
                prior = before @ transform_xy(displacement * np.cos(yaw / 2), displacement * np.sin(yaw / 2), yaw)
                match = self.solve(points, prior)
                recovered = match is None
                if match is None and visual_prior is not None:
                    age = (camera_stamp - stamp) / 1e9
                    camera_yaw = self.yaw_between(inertial, stamp, camera_stamp)
                    scan_from_camera = transform_xy(predicted_speed * age, 0., camera_yaw)
                    guess = visual_prior @ np.linalg.inv(scan_from_camera)
                    if np.linalg.norm(guess[:2, 2] - prior[:2, 2]) <= 1.2:
                        match = self.solve(points, guess)
                if (match is None and stamp - self.last_match >= 450_000_000 and predicted_speed <= 0.55
                        and np.linalg.norm(self.last_matched_pose[:2, 2] - prior[:2, 2]) <= 1.2):
                    match = self.solve(points, self.last_matched_pose)
                self.pose = prior
                self.speed = predicted_speed
                self.inliers = 0
                if match is not None:
                    self.pose, self.inliers, residual = match
                    matched_dt = (stamp - self.last_match) / 1e9
                    delta = self.last_matched_pose[:2, :2].T @ (
                        self.pose[:2, 2] - self.last_matched_pose[:2, 2])
                    if matched_dt <= 1.0:
                        self.speed = 0.50 * predicted_speed + 0.50 * np.clip(delta[0] / matched_dt, 0., 7.)
                    self.last_match = stamp
                    self.last_matched_pose = self.pose.copy()
                    self.matches += 1
                    self.recovered_scans += int(recovered)
                    self.residuals.append(residual)
                    self.extend(points)
                self.stamp = stamp
        if (camera_stamp - self.last_match) / 1e9 > 0.45:
            return None
        age = (camera_stamp - self.stamp) / 1e9
        yaw = self.yaw_between(inertial, self.stamp, camera_stamp)
        return self.pose @ transform_xy(self.speed * age, 0., yaw)

    def summary(self):
        return {'scans': self.scans, 'matched_scans': self.matches, 'recovered_scans': self.recovered_scans,
                'map_points': len(self.landmarks),
                'median_cones_per_scan': float(np.median(self.return_counts)) if self.return_counts else None,
                'median_registration_residual_m': float(np.median(self.residuals)) if self.residuals else None}
