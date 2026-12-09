"""Rectified RGB geometry and planar visual odometry for the ADS-DV."""

from dataclasses import dataclass
from math import cos, radians, sin

import cv2
import numpy as np


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    baseline: float
    mount_height: float
    pitch_deg: float
    forward: float = 0.0
    left: float = 0.0

    @property
    def intrinsics(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]])

    @property
    def vehicle_from_camera(self):
        pitch = radians(self.pitch_deg)
        return np.array([
            [0, -sin(pitch), cos(pitch), self.forward],
            [-1, 0, 0, self.left],
            [0, -cos(pitch), -sin(pitch), self.mount_height],
            [0, 0, 0, 1],
        ])

    def rays(self, pixels):
        u, v = np.asarray(pixels).reshape(-1, 2).T
        return np.column_stack(((u - self.cx) / self.fx, (v - self.cy) / self.fy, np.ones(len(u))))

    def camera_points(self, pixels, disparity=None):
        rays = self.rays(pixels)
        if disparity is None:
            ground_slope = (rays @ self.vehicle_from_camera[:3, :3].T)[:, 2]
            depth = np.full(len(rays), np.nan)
            np.divide(-self.mount_height, ground_slope, where=ground_slope < -0.02, out=depth)
        else:
            depth = np.full(len(rays), np.nan)
            np.divide(self.fx * self.baseline, disparity, where=disparity >= 1.5, out=depth)
        return rays * depth[:, None]

    def vehicle_points(self, points):
        transform = self.vehicle_from_camera
        return points @ transform[:3, :3].T + transform[:3, 3]


class Stereo:
    def __init__(self, width, max_disparity=128):
        if width < 160:
            raise ValueError('Stereo RGB width must be at least 160 pixels.')
        self.disparity_count = min(max_disparity, (width // 4 // 16) * 16)
        self.matcher = cv2.StereoSGBM_create(
            numDisparities=self.disparity_count, blockSize=5, P1=8 * 25, P2=32 * 25,
            disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=40, speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def compute(self, left, right):
        # SGBM discards the first numDisparities columns. Pad the left edge so
        # we can still measure cones near that edge when both views see them.
        padding = self.disparity_count
        padded = [cv2.copyMakeBorder(im, 0, 0, padding, 0, cv2.BORDER_REPLICATE)
                  for im in (left, right)]
        disparity = self.matcher.compute(*padded)[:, padding:].astype(np.float32) / 16
        disparity[disparity > np.arange(disparity.shape[1])[None, :] - 2] = 0
        return disparity


def cone_position(camera, box, disparity=None):
    x0, y0, x1, y1 = box
    u = (x0 + x1) / 2
    if y1 >= camera.height - 1 and disparity is None:
        return None  # The contact point can be outside the image.
    if disparity is None:
        point = camera.camera_points([[u, y1]])[0]
    else:
        width, height = x1 - x0, y1 - y0
        u0, u1 = int(u - 0.17 * width), int(u + 0.17 * width) + 1
        v0, v1 = int(y0 + 0.42 * height), int(y0 + 0.79 * height) + 1
        roi = disparity[max(0, v0):v1, max(0, u0):u1]
        valid = roi[roi >= 1.5]
        if valid.size < max(4, 0.25 * roi.size):
            return None
        median = np.median(valid)
        if np.median(np.abs(valid - median)) > max(1.0, median * 0.15):
            return None
        point = camera.camera_points([[u, (v0 + v1) / 2]], np.array([median]))[0]
    x, y = camera.vehicle_points(point)[:2]
    if not np.isfinite([x, y]).all() or not 0.5 <= x <= 40:
        return None
    return float(x), float(y)


def ground_height_from_pair(camera, left, right):
    """Measure the static camera-to-road height from one rectified setup pair."""
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (left, right)]
    disparity = Stereo(camera.width).compute(*gray)
    u, v = np.meshgrid(np.arange(int(0.12 * camera.width), int(0.88 * camera.width), 5),
                       np.arange(int(0.58 * camera.height), int(0.84 * camera.height), 5))
    samples = np.column_stack((u.ravel(), v.ravel()))
    points = camera.camera_points(samples, disparity[v, u].ravel())
    heights = -(points @ camera.vehicle_from_camera[2, :3])
    valid = heights[np.isfinite(heights) & (heights > 0.25) & (heights < 2.5)]
    if len(valid) < 200 or np.median(np.abs(valid - np.median(valid))) > 0.12:
        raise ValueError('Unable to calibrate camera height from the setup image. Use flat, textured ground.')
    return float(np.median(valid))


def transform_xy(x, y, yaw):
    return np.array([[cos(yaw), -sin(yaw), x], [sin(yaw), cos(yaw), y], [0, 0, 1]])


def pose_xy(transform):
    return float(transform[0, 2]), float(transform[1, 2]), float(np.arctan2(transform[1, 0], transform[0, 0]))


def fit_rigid_xy(source, target):
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    u, _, vh = np.linalg.svd((target - target_center).T @ (source - source_center))
    rotation = u @ np.diag([1, np.linalg.det(u @ vh)]) @ vh
    return rotation, target_center - rotation @ source_center


class VisualOdometry:
    def __init__(self, camera):
        self.camera = camera
        self.pose = np.eye(3)
        self.anchor = None
        self.mount = camera.vehicle_from_camera
        self.camera_from_vehicle = np.linalg.inv(self.mount)
        self.intrinsics = camera.intrinsics

    def _set_anchor(self, gray, disparity, t):
        mask = np.zeros_like(gray)
        row = int(self.camera.cy - self.camera.fy * np.tan(radians(self.camera.pitch_deg)))
        mask[max(0, row + 20):-8, 6:-6] = 255
        features = cv2.goodFeaturesToTrack(
            gray, maxCorners=550, qualityLevel=0.008, minDistance=7, mask=mask,
        )
        pixels = np.empty((0, 2), np.float32) if features is None else features.reshape(-1, 2)
        samples = None
        if disparity is not None:
            u, v = np.rint(pixels).astype(int).T
            samples = disparity[v, u]
        points = self.camera.camera_points(pixels, samples)
        keep = (points[:, 2] >= 1.3) & (points[:, 2] <= 28)
        self.anchor = (gray, pixels[keep], points[keep], t)
        return int(np.count_nonzero(keep))

    def reseed(self, gray, disparity, t):
        """Track fresh features after an inertial bridge; keep the raw VO origin."""
        if self.anchor is not None and t - self.anchor[3] >= 0.28:
            self._set_anchor(gray, disparity, t)

    def step(self, gray, disparity, t):
        if self.anchor is None:
            count = self._set_anchor(gray, disparity, t)
            return self.pose.copy(), 'origin', count
        last, pixels, points, previous_t = self.anchor
        if len(pixels) >= 12:
            current, forward, _ = cv2.calcOpticalFlowPyrLK(last, gray, pixels, None, maxLevel=3)
            backward, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, last, current, None, maxLevel=3)
            good = (forward.ravel() == 1) & (reverse.ravel() == 1)
            good &= np.linalg.norm(backward - pixels, axis=1) < 1.2
            good &= np.isfinite(current).all(axis=1)
            if np.count_nonzero(good) >= 12:
                if disparity is None:
                    return self._estimate_ground(gray, t, previous_t, points[good], current[good])
                return self._estimate(gray, disparity, t, previous_t, points[good], current[good])
        return None, 'lost', 0

    def _estimate_ground(self, gray, t, previous_t, points, current):
        previous_xy = self.camera.vehicle_points(points)[:, :2]
        current_xy = self.camera.vehicle_points(self.camera.camera_points(current))[:, :2]
        good = np.isfinite(current_xy).all(axis=1) & (current_xy[:, 0] < 28)
        old, new = previous_xy[good], current_xy[good]
        if len(old) < 12:
            return None, 'lost', 0
        _, inliers = cv2.estimateAffinePartial2D(new, old, method=cv2.RANSAC,
                                                ransacReprojThreshold=0.14, maxIters=1200)
        if inliers is None or np.count_nonzero(inliers) < max(10, len(old) * 0.45):
            return None, 'lost', 0
        mask = inliers.ravel() != 0
        old, new = old[mask], new[mask]
        rotation, translation = fit_rigid_xy(new, old)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        residual = np.linalg.norm(old - (new @ rotation.T + translation), axis=1)
        if np.median(residual) > 0.18:
            return None, 'lost', len(old)
        return self._advance(gray, None, t, previous_t, *translation, yaw, len(old))

    def _estimate(self, gray, disparity, t, previous_t, points, current):
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            points, current, self.intrinsics, None, iterationsCount=100,
            reprojectionError=2.0, confidence=0.995, flags=cv2.SOLVEPNP_EPNP,
        )
        if not success or len(inliers) < max(10, 0.40 * len(points)):
            return None, 'lost', 0
        keep = inliers.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(points[keep], current[keep], self.intrinsics, None, rvec, tvec)
        rotation, _ = cv2.Rodrigues(rvec)
        old_camera_from_new = np.eye(4)
        old_camera_from_new[:3, :3] = rotation.T
        old_camera_from_new[:3, 3] = (-rotation.T @ tvec).ravel()
        motion = self.mount @ old_camera_from_new @ self.camera_from_vehicle
        x, y, z = motion[:3, 3]
        yaw = np.arctan2(motion[1, 0], motion[0, 0])
        if abs(z) > 0.28 + (t - previous_t) or motion[2, 2] < 0.94:
            return None, 'lost', len(keep)
        return self._advance(gray, disparity, t, previous_t, x, y, yaw, len(keep))

    def _advance(self, gray, disparity, t, previous_t, x, y, yaw, inliers):
        elapsed = max(t - previous_t, 0.01)
        if np.hypot(x, y) > 0.35 + 24 * elapsed or abs(yaw) > 0.20 + 2.5 * elapsed:
            return None, 'lost', inliers
        self.pose = self.pose @ transform_xy(x, y, yaw)
        self._set_anchor(gray, disparity, t)
        return self.pose.copy(), 'tracked', inliers


class ConeMap:
    """Accumulate classified near-range cone observations in the visual map frame."""

    def __init__(self):
        self.landmarks = {}

    def update(self, pose, boxes):
        associations = set()
        for box in sorted(boxes, key=lambda value: -value.score):
            if box.label == 'unknown' or box.position is None or not 2 <= box.position[0] <= 13:
                continue
            position = (pose @ [*box.position, 1])[:2]
            landmarks = self.landmarks.setdefault(box.label, [])
            nearest = min(
                ((np.linalg.norm(position - old), i) for i, (old, count) in enumerate(landmarks)),
                default=(float('inf'), -1),
            )
            distance, index = nearest
            if distance > 0.9:
                associations.add((box.label, len(landmarks)))
                landmarks.append((position, 1))
            elif (box.label, index) not in associations:
                previous, count = landmarks[index]
                weight = 1 / min(12, count + 1)
                landmarks[index] = ((1 - weight) * previous + weight * position, count + 1)
                associations.add((box.label, index))

    def confirmed(self):
        return [(label, *position.tolist(), count)
                for label, landmarks in sorted(self.landmarks.items())
                for position, count in landmarks if count >= 3]
