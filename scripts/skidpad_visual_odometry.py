"""Use classified camera observations and the published skidpad circle geometry."""

from math import atan2, cos, sin

import numpy as np

from ddt_course import NOSE
from vision_geometry import cone_position, pose_xy, transform_xy


class SkidpadVisualOdometry:
    """Register metric cone measurements to an online map and the two circles."""

    radius = 9.125
    origin = np.array([NOSE + 15., 0.])
    colors = ('blue', 'yellow', 'large_orange')

    def __init__(self, camera, gate_pair):
        self.camera = camera
        self.gate_pair = gate_pair
        self.centers = self.origin + [[0., -self.radius], [0., self.radius]]
        self.radii = np.array([[10.625, 7.625], [7.625, 10.625]])
        self.points = np.empty((0, 2))
        self.labels = np.empty(0, dtype=int)
        self.counts = np.empty(0, dtype=int)
        self.pose = np.eye(3)
        self.speed = 0.
        self.last_t = None
        self.fits = []
        self.gates = 0
        self.active = 0
        self.inner_phases = [None, None]
        self.phase_samples = [[], []]
        self.sector_fits = []
        self.previous_observations = np.empty((0, 2))
        self.previous_labels = np.empty(0, dtype=int)
        self.previous_anchors = np.empty((0, 2))

    def observations(self, boxes):
        values, labels = [], []
        for box in boxes:
            if box.score < 0.38 or box.label not in self.colors:
                continue
            mono = cone_position(self.camera, box.xyxy)
            if mono is None or not 2.4 <= mono[0] <= 10.5 or abs(mono[1]) > 8.:
                continue
            position = np.asarray(mono)
            if box.position is not None:
                stereo = np.asarray(box.position)
                if np.linalg.norm(position - stereo) <= 0.38:
                    position = 0.75 * position + 0.25 * stereo
            values.append(position)
            labels.append(self.colors.index(box.label))
        return np.asarray(values, dtype=float).reshape(-1, 2), np.asarray(labels, dtype=int)

    @staticmethod
    def project(observations, pose):
        return observations @ pose[:2, :2].T + pose[:2, 2]

    def associates(self, world, labels):
        if len(self.points) == 0 or len(world) == 0:
            return np.empty(0, dtype=int), np.empty(0, dtype=int)
        distance = np.linalg.norm(world[:, None, :] - self.points[None, :, :], axis=2)
        allowed = labels[:, None] == self.labels[None, :]
        candidates = np.argwhere(allowed & (distance < 0.58))
        if not len(candidates):
            return np.empty(0, dtype=int), np.empty(0, dtype=int)
        ordered = candidates[np.argsort(distance[candidates[:, 0], candidates[:, 1]])]
        known, seen, matches = set(), set(), []
        for i, j in ordered:
            if i not in seen and j not in known:
                seen.add(i)
                known.add(j)
                matches.append((i, j))
        return np.asarray(matches).T

    def circle_residual(self, world, labels):
        indices = np.flatnonzero(labels < 2)
        delta = world[indices, None, :] - self.centers
        distance = np.linalg.norm(delta, axis=2)
        residual = distance - self.radii[labels[indices]]
        nearest = np.argmin(abs(residual), axis=1)
        error = residual[np.arange(len(indices)), nearest]
        ok = abs(error) < 0.8
        indices, nearest, error = indices[ok], nearest[ok], error[ok]
        unit = (world[indices] - self.centers[nearest])
        unit /= np.linalg.norm(unit, axis=1)[:, None]
        return indices, unit, error

    def inner_candidates(self, world, labels, circle, tolerance):
        inner = np.linalg.norm(world - self.centers[circle], axis=1)
        outer = np.linalg.norm(world - self.centers[1 - circle], axis=1)
        radial_error = abs(inner - 7.625)
        candidates = (labels == 1 - circle) & (radial_error < tolerance)
        return np.flatnonzero(candidates & (radial_error < abs(outer - 10.625)))

    def learn_sectors(self, observations, labels, pose):
        """Use regularly spaced inner cones only after the live observations support the pattern."""
        if pose[0, 2] > self.origin[0] + 2.5 or abs(pose[1, 2]) > 1.5:
            return
        world = self.project(observations, pose)
        step = np.pi / 8.
        for i in range(2):
            if self.inner_phases[i] is not None:
                continue
            chosen = self.inner_candidates(world, labels, i, 0.40)
            delta = world[chosen] - self.centers[i]
            self.phase_samples[i].extend(np.arctan2(delta[:, 1], delta[:, 0]))
            angles = np.asarray(self.phase_samples[i])
            if len(angles) < 10:
                continue
            concentration = np.mean(np.exp(16j * angles))
            phase = np.angle(concentration) / 16.
            sectors = np.mod(np.rint((angles - phase) / step).astype(int), 16)
            if abs(concentration) >= 0.87 and len(np.unique(sectors)) >= 2:
                self.inner_phases[i] = float(phase)

    def sector_matches(self, world, labels):
        indices, targets = [], []
        step = np.pi / 8.
        for i, phase in enumerate(self.inner_phases):
            if phase is None:
                continue
            selected = self.inner_candidates(world, labels, i, 0.60)
            delta = world[selected] - self.centers[i]
            angles = np.arctan2(delta[:, 1], delta[:, 0])
            sectors = np.mod(np.rint((angles - phase) / step).astype(int), 16)
            predicted = phase + sectors * step
            points = self.centers[i] + 7.625 * np.column_stack((np.cos(predicted), np.sin(predicted)))
            errors = np.linalg.norm(world[selected] - points, axis=1)
            order = np.argsort(errors)
            _, unique = np.unique(sectors[order], return_index=True)
            choose = order[unique]
            choose = choose[errors[choose] < 0.85]
            indices.extend(selected[choose])
            targets.extend(points[choose])
        return np.asarray(indices, dtype=int), np.asarray(targets).reshape(-1, 2)

    def carry_sectors(self, observations, labels, motion):
        targets = np.full(observations.shape, np.nan)
        old, new = self.previous_observations, self.project(observations, motion)
        if not len(old) or not len(new):
            return targets
        distance = np.linalg.norm(new[:, None, :] - old[None, :, :], axis=2)
        allowed = (labels[:, None] == self.previous_labels[None, :])
        allowed &= np.isfinite(self.previous_anchors[:, 0])[None, :]
        candidates = np.argwhere(allowed & (distance <= 0.42))
        order = np.argsort(distance[candidates[:, 0], candidates[:, 1]])
        claimed = set()
        for i, j in candidates[order]:
            if j not in claimed and not np.isfinite(targets[i, 0]):
                claimed.add(j)
                targets[i] = self.previous_anchors[j]
        return targets

    @staticmethod
    def angle_delta(new, old):
        return (new - old + np.pi) % (2 * np.pi) - np.pi

    def fit(self, observations, labels, prior, carried):
        state = np.asarray(pose_xy(prior))
        estimate = state.copy()
        gate_pose = None
        if abs(state[2]) < 1.10 and abs(state[0] - self.origin[0]) < 11.:
            axes = prior[:2, :2]
            gate = self.gate_pair([axes @ p for p, label in zip(observations, labels) if label == 2],
                                  aligned=True)
            if gate is not None:
                point, normal = gate
                yaw = self.angle_delta(state[2] - atan2(normal[1], normal[0]), state[2]) + state[2]
                world_from_vehicle = transform_xy(0., 0., yaw)[:2, :2]
                location = self.origin - world_from_vehicle @ axes.T @ point
                if np.linalg.norm(location - state[:2]) < 3.3 and abs(yaw - state[2]) < 0.58:
                    gate_pose = np.r_[location, yaw]
                    self.gates += 1
        used = 0
        anchored = 0
        accepted = carried.copy()
        for _ in range(4):
            pose = transform_xy(*estimate)
            world = self.project(observations, pose)
            rotated = world - estimate[:2]
            yaw_gradient = rotated[:, ::-1] * [-1., 1.]
            jacobian = np.broadcast_to(np.eye(2, 3), (len(world), 2, 3)).copy()
            jacobian[:, :, 2] = yaw_gradient
            measured, mapped = self.associates(world, labels)
            residual = (world[measured] - self.points[mapped]).ravel()
            adaptive = np.clip(0.19 / np.maximum(abs(residual), 1e-4), 0.12, 1.)
            range_weight = 1. / (1. + 0.020 * np.square(observations[measured, 0]))
            weight = adaptive * np.repeat(range_weight, 2)
            matrix = jacobian[measured].reshape(-1, 3)
            arcs, unit, error = self.circle_residual(world, labels)
            arc_jac = np.einsum('ni,nij->nj', unit, jacobian[arcs])
            arc_weight = 0.37 / (1. + 0.026 * np.square(observations[arcs, 0]))
            arc_weight *= np.minimum(1., 0.2 / np.maximum(abs(error), 1e-4))
            hessian = matrix.T @ (matrix * weight[:, None]) + arc_jac.T @ (arc_jac * arc_weight[:, None])
            gradient = matrix.T @ (weight * residual) + arc_jac.T @ (arc_weight * error)
            indices, targets = self.sector_matches(world, labels)
            accepted = carried.copy()
            untracked = ~np.isfinite(accepted[indices, 0])
            accepted[indices[untracked]] = targets[untracked]
            grid_distance = np.linalg.norm(world - accepted, axis=1)
            accepted[grid_distance > 1.2] = np.nan
            indices = np.flatnonzero(np.isfinite(accepted[:, 0]))
            targets = accepted[indices]
            anchored = len(indices)
            grid_error = (world[indices] - targets).ravel()
            grid_jac = jacobian[indices].reshape(-1, 3)
            tracked = np.repeat(np.where(np.isfinite(carried[indices, 0]), 2.1, 1.2), 2)
            grid_weight = tracked * np.minimum(1., 0.22 / np.maximum(abs(grid_error), 1e-4))
            hessian += grid_jac.T @ (grid_jac * grid_weight[:, None])
            gradient += grid_jac.T @ (grid_weight * grid_error)
            if gate_pose is not None:
                delta = estimate - gate_pose
                gate_weight = np.array([0.18, 0.80, 13.0])
                gate_weight *= np.minimum(1., np.array([0.45, 0.65, 0.20]) / np.maximum(abs(delta), 1e-4))
                hessian += np.diag(gate_weight)
                gradient += gate_weight * delta
            stiffness = np.array([0.08, 0.10, 1.2])
            hessian += np.diag(stiffness)
            gradient += stiffness * (estimate - state)
            update = -np.linalg.solve(hessian, gradient)
            estimate += np.clip(update, [-0.14, -0.14, -0.035], [0.14, 0.14, 0.035])
            used = len(measured)
            if np.linalg.norm(update) < 0.004:
                break
        return transform_xy(*estimate), used, anchored, accepted

    def extend(self, observations, labels, pose):
        world = self.project(observations, pose)
        if not len(world):
            return
        for index, unit, error in zip(*self.circle_residual(world, labels)):
            world[index] -= 0.85 * error * unit
        indices, mapped = self.associates(world, labels)
        for i, j in zip(indices, mapped):
            self.counts[j] += 1
            if self.counts[j] < 18:
                self.points[j] += (world[i] - self.points[j]) * min(0.18, 0.7 / self.counts[j])
        new = np.ones(len(world), dtype=bool)
        if len(self.points):
            distance = np.linalg.norm(world[:, None, :] - self.points[None, :, :], axis=2)
            same_color = labels[:, None] == self.labels[None, :]
            new = ~np.any((distance < 0.74) & same_color, axis=1)
        keep = new & (np.linalg.norm(world - self.origin, axis=1) < 22.)
        self.points = np.vstack((self.points, world[keep]))
        self.labels = np.r_[self.labels, labels[keep]]
        self.counts = np.r_[self.counts, np.ones(np.count_nonzero(keep), dtype=int)]

    def step(self, t, decoded_boxes, motion, visual_speed):
        observations, labels = self.observations(decoded_boxes)
        previous = self.pose
        if self.last_t is None:
            self.last_t = t
            self.extend(observations, labels, self.pose)
            return self.pose.copy(), np.eye(3)
        dt = max(0.015, t - self.last_t)
        self.last_t = t
        prior = previous @ motion if motion is not None else previous
        if len(observations) >= 3:
            self.learn_sectors(observations, labels, prior)
            carried = self.carry_sectors(observations, labels, motion if motion is not None else np.eye(3))
            self.pose, self.active, anchored, accepted = self.fit(observations, labels, prior, carried)
            self.fits.append(self.active)
            self.sector_fits.append(anchored)
            self.extend(observations, labels, self.pose)
            self.previous_observations = observations
            self.previous_labels = labels
            self.previous_anchors = accepted
        else:
            self.pose, self.active = prior, 0
            self.previous_observations = np.empty((0, 2))
        delta = np.linalg.inv(previous) @ self.pose
        instant = float(np.clip(delta[0, 2] / dt, 0., 4.0))
        self.speed = 0.80 * self.speed + 0.20 * (0.75 * instant + 0.25 * max(0., visual_speed))
        return self.pose.copy(), delta

    def summary(self):
        return {'map_cones': len(self.points), 'fitted_frames': len(self.fits),
                'median_associations': float(np.median(self.fits)) if self.fits else None,
                'gate_observations': self.gates, 'observed_inner_ring_phases_rad': self.inner_phases,
                'frames_with_inner_sector_matches': int(np.count_nonzero(self.sector_fits))}
