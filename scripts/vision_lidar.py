"""Associate FSDS sensor-local LiDAR returns with the RGB cone detector."""

from collections import defaultdict

import numpy as np

from vision_detection import Box, iou


LIDAR_NAME = 'Lidar'
LIDAR_MOUNT = (1.15, 0., 0.62)
LIDAR_SETTINGS = {
    'SensorType': 6, 'Enabled': True,
    'X': LIDAR_MOUNT[0], 'Y': LIDAR_MOUNT[1], 'Z': LIDAR_MOUNT[2],
    'NumberOfLasers': 32, 'PointsPerScan': 9000, 'RotationsPerSecond': 10, 'Range': 35,
    'VerticalFOVUpper': 5, 'VerticalFOVLower': -22,
    'HorizontalFOVStart': 0, 'HorizontalFOVEnd': 359, 'DrawDebugPoints': False,
}


class LidarFusion:
    def __init__(self, camera, height_adjustment):
        self.camera_from_car = np.linalg.inv(camera.vehicle_from_camera)
        self.intrinsics = camera.intrinsics
        self.mount = np.asarray(LIDAR_MOUNT) + [0., 0., height_adjustment]
        self.ages = []
        self.scan_lengths = []
        self.replacements = 0
        self.frames = 0
        self.stereo_boxes = []
        self.lidar_boxes = []

    def project(self, scan, stamp, speed, inertial):
        if scan is None:
            return np.empty((0, 2)), np.empty((0, 3))
        scan_stamp, points = scan
        age = (stamp - scan_stamp) / 1e9
        self.scan_lengths.append(len(points))
        if not 0 <= age <= 0.18:
            return np.empty((0, 2)), np.empty((0, 3))
        self.ages.append(age)
        car = points + self.mount
        if age:
            motion = inertial.preintegrate(scan_stamp, stamp) if inertial is not None else None
            yaw = motion[0] if motion is not None and abs(motion[0]) < 0.35 else 0.
            c, s = np.cos(yaw), np.sin(yaw)
            car[:, :2] = (car[:, :2] - [speed * age, 0.]) @ [[c, -s], [s, c]]
        car = car[(car[:, 0] > 1.6) & (car[:, 2] > 0.065) & (car[:, 2] <= 0.76)]
        xyz = car @ self.camera_from_car[:3, :3].T + self.camera_from_car[:3, 3]
        visible = xyz[:, 2] > 0.5
        xyz, car = xyz[visible], car[visible]
        pixels = (xyz / xyz[:, 2, None]) @ self.intrinsics.T
        return pixels[:, :2], car

    @staticmethod
    def range_for(box, pixels, points):
        x0, y0, x1, y1 = box.xyxy
        margin = min(9., max(2., 0.12 * (x1 - x0)))
        u, v = pixels.T
        hits = points[(u >= x0 - margin) & (u <= x1 + margin) & (v >= y0 - 3) & (v <= y1 + 3)]
        if len(hits) < 3:
            return None
        nearest = np.sort(hits[:, 0])[1]
        close = hits[np.abs(hits[:, 0] - nearest) < 0.30]
        if len(close) < 3 or np.ptp(close[:, 1]) > 0.45 or np.ptp(close[:, 2]) < 0.022:
            return None
        xy = np.median(close[:, :2], axis=0)
        # A ray first touches the surface of the cone. Offset toward its axis.
        xy += (0.08 if box.label == 'large_orange' else 0.06) * xy / np.linalg.norm(xy)
        return tuple(map(float, xy))

    def fuse(self, stereo_boxes, scan, stamp, speed, inertial):
        pixels, points = self.project(scan, stamp, speed, inertial)
        self.frames += 1
        self.stereo_boxes = stereo_boxes
        self.lidar_boxes = [Box(box.label, box.xyxy, box.score, self.range_for(box, pixels, points))
                            for box in stereo_boxes]
        self.replacements += sum(box.position is not None for box in self.lidar_boxes)
        return [lidar if lidar.position is not None else stereo
                for stereo, lidar in zip(stereo_boxes, self.lidar_boxes)]

    def summary(self):
        return {'frames': self.frames, 'frames_with_timely_scan': len(self.ages),
                'median_scan_age_ms': 1000 * float(np.median(self.ages)) if self.ages else None,
                'median_raw_points': float(np.median(self.scan_lengths)) if self.scan_lengths else None,
                'cone_ranges_from_lidar': self.replacements}


class ConeRangeScore:
    """Score both range estimates on the same RGB detections and truth matches."""

    def __init__(self):
        self.errors = defaultdict(list)
        self.matches = 0

    def update(self, stereo, lidar, truth):
        remaining = set(range(len(truth)))
        for i in sorted(range(len(stereo)), key=lambda i: -stereo[i].score):
            box = stereo[i]
            overlap, match = max(((iou(box.xyxy, truth[j]['xyxy']), j) for j in remaining
                                  if box.label == truth[j]['label']), default=(0, -1))
            if overlap < 0.5:
                continue
            remaining.remove(match)
            self.matches += 1
            xy = truth[match]['position']
            measured = box.position, lidar[i].position
            errors = [float(np.linalg.norm(np.asarray(p) - xy)) if p is not None else None for p in measured]
            for name, error in zip(('stereo', 'lidar'), errors):
                if error is not None:
                    self.errors[name].append(error)
            if all(error is not None for error in errors):
                self.errors['paired_stereo'].append(errors[0])
                self.errors['paired_lidar'].append(errors[1])

    def summary(self):
        def stats(errors):
            return {'count': len(errors), 'rmse_m': float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                    'p95_m': float(np.percentile(errors, 95)) if errors else None}
        return {'matched_rgb_boxes': self.matches,
                **{name: stats(self.errors[name]) for name in ('stereo', 'lidar', 'paired_stereo', 'paired_lidar')}}
