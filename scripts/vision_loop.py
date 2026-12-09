"""Refine stereo odometry with cone motion and an independently verified RGB loop."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from vision_detection import read_bgr
from vision_geometry import Camera, Stereo, fit_rigid_xy, pose_xy, transform_xy
from vision_pipeline import draw_trajectories, odometry_summary


def pose_from_row(row, prefix=''):
    columns = [prefix + name for name in ('x_m', 'y_m', 'yaw_rad')]
    return transform_xy(*(float(row[k]) for k in columns)) if row[columns[0]] else None


def associate_cones(previous, current, motion_prior):
    candidates = []
    for j, (new_label, new) in enumerate(current):
        projected = (motion_prior @ [*new, 1])[:2]
        for i, (old_label, old) in enumerate(previous):
            if old_label == new_label:
                distance = np.linalg.norm(projected - old)
                if distance < 0.35:
                    candidates.append((distance, i, j))
    used_old, used_new = set(), set()
    pairs = []
    for _, i, j in sorted(candidates):
        if i not in used_old and j not in used_new:
            used_old.add(i)
            used_new.add(j)
            pairs.append((previous[i][1], current[j][1]))
    if len(pairs) < 3:
        return None
    old, new = (part.copy() for part in np.asarray(pairs).transpose(1, 0, 2))
    _, inliers = cv2.estimateAffinePartial2D(new, old, method=cv2.RANSAC,
                                            ransacReprojThreshold=0.22, maxIters=400)
    if inliers is None or np.count_nonzero(inliers) < max(3, len(pairs) * 0.55):
        return None
    mask = inliers.ravel() != 0
    old, new = old[mask], new[mask]
    rotation, translation = fit_rigid_xy(new, old)
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    x, y = translation
    if (max(np.ptp(new, axis=0)) <= 1.5 or abs(yaw) >= 0.12
            or not -0.10 < x < 0.80 or abs(y) >= 0.34
            or np.median(np.linalg.norm(old - (new @ rotation.T + translation), axis=1)) >= 0.20):
        return None
    return transform_xy(x, y, yaw)


class ConeOdometry:
    """Fuse adjacent-frame stereo motion and classified cone observations."""

    def __init__(self):
        self.pose = np.eye(3)
        self.prior = np.eye(3)
        self.previous_raw = None
        self.previous_cones = None
        self.gap = 0

    def observe(self, raw, cones, motion_prior=None):
        if self.previous_cones is None:
            self.previous_raw, self.previous_cones = raw, cones
            return np.eye(3), 'origin'
        flow = np.linalg.inv(self.previous_raw) @ raw if self.previous_raw is not None and raw is not None else None
        cone = associate_cones(self.previous_cones, cones, self.prior if motion_prior is None else motion_prior)
        if flow is not None and cone is not None:
            a, b = np.asarray(pose_xy(flow)), np.asarray(pose_xy(cone))
            conflict = np.linalg.norm(a[:2] - b[:2]) > 0.15 or abs(a[2] - b[2]) > 0.04
            weight = 0.85 if conflict else 0.15
            motion, state = transform_xy(*((1 - weight) * a + weight * b)), 'fused'
        elif cone is not None:
            motion, state = cone, 'cones'
        elif flow is not None:
            motion, state = flow, 'flow'
        else:
            motion, state = None, 'lost'
        self.previous_raw, self.previous_cones = raw, cones
        return motion, state

    def step(self, raw, cones):
        motion, state = self.observe(raw, cones)
        if motion is None:
            motion, state = (self.prior, 'predicted') if self.gap < 4 else (None, 'lost')
            self.gap += 1
        else:
            self.gap = 0
        if motion is not None:
            self.pose = self.pose @ motion
            self.prior = motion
        return (self.pose.copy() if motion is not None else None), state, motion


def fuse_cones(path, states):
    measurements = defaultdict(list)
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['mode'] != 'stereo' or not row['forward_m'] or row['class'] == 'unknown':
                continue
            x, y, confidence = (float(row[k]) for k in ('forward_m', 'left_m', 'confidence'))
            if 2 < x < 14 and abs(y) < 9 and confidence > 0.45:
                measurements[int(row['frame'])].append((row['class'], np.array([x, y])))
    filter_ = ConeOdometry()
    frame_states = []
    for frame, _, raw, truth in states:
        estimate, state, _ = filter_.step(raw, measurements[frame])
        frame_states.append((frame, state, estimate, truth))
    return frame_states


def rgb_loop_motion(matcher, camera, old_features, old_points, new_features, new_pixels):
    if old_features is None or new_features is None:
        return None
    matches = [m for pair in matcher.knnMatch(old_features, new_features, k=2) if len(pair) == 2
               for m, n in [pair] if m.distance < 0.72 * n.distance]
    unique = {}
    for match in sorted(matches, key=lambda item: item.distance):
        unique.setdefault(match.trainIdx, match)
    if len(unique) < 20:
        return None
    points = old_points[[m.queryIdx for m in unique.values()]]
    pixels = new_pixels[list(unique)]
    valid = (points[:, 2] >= 2) & (points[:, 2] <= 27)
    if np.count_nonzero(valid) < 20:
        return None
    points, pixels = points[valid], pixels[valid]
    intrinsics = camera.intrinsics
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        points, pixels, intrinsics, None, iterationsCount=150,
        reprojectionError=2.5, confidence=0.999, flags=cv2.SOLVEPNP_EPNP,
    )
    if not success or len(inliers) < max(18, len(points) * 0.50):
        return None
    keep = inliers.ravel()
    if np.ptp(pixels[keep, 0]) < camera.width * 0.20:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(points[keep], pixels[keep], intrinsics, None, rvec, tvec)
    new_from_old = np.eye(4)
    new_from_old[:3, :3] = cv2.Rodrigues(rvec)[0]
    new_from_old[:3, 3] = tvec.ravel()
    mount = camera.vehicle_from_camera
    motion = mount @ np.linalg.inv(new_from_old) @ np.linalg.inv(mount)
    translation = motion[:3, 3]
    angle = np.arctan2(motion[1, 0], motion[0, 0])
    if abs(translation[2]) > 0.35 or motion[2, 2] < 0.96 or np.linalg.norm(translation[:2]) > 4.5:
        return None
    return len(keep), transform_xy(*translation[:2], angle)


def find_loop(sequence, keyframes, camera):
    detector = cv2.ORB_create(nfeatures=1200, fastThreshold=12)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    stereo = Stereo(camera.width)
    rgb = {}
    depth = {}
    with (sequence / 'frames.csv').open(newline='', encoding='utf-8') as stream:
        paths = {int(row['frame']): row for row in csv.DictReader(stream)}
    mask = np.zeros((camera.height, camera.width), np.uint8)
    mask[round(camera.cy + 10):round(camera.height * 0.91)] = 255
    best = None
    for i, current in enumerate(keyframes):
        for old in keyframes[:i]:
            if current[1] - old[1] < 22:
                break
            delta = np.linalg.inv(old[2]) @ current[2]
            if np.linalg.norm(delta[:2, 2]) > 9 or abs(pose_xy(delta)[2]) > 0.5:
                continue
            for frame in (old[3], current[3]):
                if frame not in rgb:
                    gray = cv2.cvtColor(read_bgr(sequence / paths[frame]['left']), cv2.COLOR_BGR2GRAY)
                    keypoints, features = detector.detectAndCompute(gray, mask)
                    rgb[frame] = gray, np.array([p.pt for p in keypoints], np.float32), features
            old_image, old_pixels, old_features = rgb[old[3]]
            _, new_pixels, new_features = rgb[current[3]]
            if old_features is None or new_features is None:
                continue
            if old[3] not in depth:
                right = cv2.cvtColor(read_bgr(sequence / paths[old[3]]['right']), cv2.COLOR_BGR2GRAY)
                disparities = stereo.compute(old_image, right)
                u, v = np.rint(old_pixels).astype(int).T
                depth[old[3]] = camera.camera_points(old_pixels, disparities[v, u])
            result = rgb_loop_motion(matcher, camera, old_features, depth[old[3]], new_features, new_pixels)
            if result is None:
                continue
            count, relative = result
            correction = old[2] @ relative @ np.linalg.inv(current[2])
            if abs(pose_xy(correction)[2]) > 0.45:
                continue
            if best is None or count > best[0]:
                best = count, old[0], current[0], correction
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    metadata = json.loads((args.sequence / 'sequence.json').read_text(encoding='utf-8'))
    camera = Camera(**metadata['camera'])
    with (args.replay / 'trajectory.csv').open(newline='', encoding='utf-8') as stream:
        rows = [row for row in csv.DictReader(stream) if row['mode'] == 'stereo']
    if not rows:
        parser.error('The replay must contain stereo visual odometry.')
    states = [(int(row['frame']), row['state'], pose_from_row(row), pose_from_row(row, 'truth_')) for row in rows]
    fused = fuse_cones(args.replay / 'cones.csv', states)
    keyframes = [(i, float(row['t_s']), state[2], state[0]) for i, (row, state) in enumerate(zip(rows, fused))
                 if i % 8 == 0 and state[2] is not None and state[1] != 'predicted']
    closure = find_loop(args.sequence, keyframes, camera)
    args.out.mkdir(parents=True, exist_ok=False)
    report = {'accepted_loop': None, 'raw': odometry_summary(states, len(rows)),
              'cone_fusion': odometry_summary(fused, len(rows)),
              'fusion_frame_states': Counter(row[1] for row in fused)}
    corrected = None
    if closure:
        count, earlier, later, adjustment = closure
        xc, yc, yaw = pose_xy(adjustment)
        corrected = []
        for i, row in enumerate(fused):
            weight = float(np.clip((i - earlier) / (later - earlier), 0, 1))
            pose = None if row[2] is None else transform_xy(weight * xc, weight * yc, weight * yaw) @ row[2]
            corrected.append((row[0], row[1], pose, row[3]))
        report.update(accepted_loop={'earlier_frame': states[earlier][0], 'later_frame': states[later][0],
                                     'geometric_inliers': count}, corrected=odometry_summary(corrected, len(rows)))
    plot = {'stereo': states, 'stereo + cones': fused}
    if corrected is not None:
        plot['stereo + loop'] = corrected
    draw_trajectories(args.out / 'refined_trajectory.png', plot)
    with (args.out / 'trajectory.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('frame', 'status', 'x_m', 'y_m', 'yaw_rad'))
        writer.writerows((frame, status, *pose_xy(pose))
                         for frame, status, pose, _ in (corrected or fused) if pose is not None)
    (args.out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
