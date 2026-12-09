"""Vision-only gate detection, autonomous counting and finish-state handling."""

from itertools import combinations
from math import atan2, cos, pi, sin

import numpy as np

from ddt_course import NOSE
from skidpad_path import SkidpadPath


class VisualGate:
    def __init__(self):
        self.pending = None
        self.crossed_at = -np.inf
        self.seen = 0
        self.debug_events = []
        self.last_range = np.inf
        self.last_travel = -np.inf

    def shift(self, correction):
        if self.pending is not None:
            point, normal, t = self.pending
            self.pending = ((correction @ [*point, 1])[:2], correction[:2, :2] @ normal, t)

    @staticmethod
    def pair(observations, aligned=False):
        left = observations if aligned else [p for p in observations if p[1] > 0.4]
        right = observations if aligned else [p for p in observations if p[1] < -0.4]
        pairs = []
        for a in left:
            for b in right:
                if (2.4 <= a[1] - b[1] <= (4.1 if aligned else 6.0)
                        and abs(a[0] - b[0]) < (0.95 if aligned else 1.65)):
                    mid = (a + b) / 2
                    if abs(mid[1]) <= (3.4 if aligned else 1.7):
                        across = a - b
                        normal = np.array([across[1], -across[0]]) / np.linalg.norm(across)
                        pairs.append((mid[0] + abs(mid[1]) + 0.85 * abs(a[0] - b[0]), mid, normal, a, b))
        if pairs:
            _, point, normal, left_cone, right_cone = min(pairs, key=lambda row: row[0])
            for _, other_point, other_normal, a, b in sorted(pairs, key=lambda row: row[0]):
                if a is left_cone or b is right_cone:
                    continue
                difference = other_point - point
                if (0.58 < normal @ difference < 2.15 and abs(difference[1]) < 0.55
                        and normal @ other_normal > 0.94):
                    return (point + other_point) / 2, normal
            return point, normal
        return None

    def step(self, observation, pose, t, travel):
        if travel - self.crossed_at < 18:
            return False
        if observation is not None:
            p, n = observation
            self.last_range, self.last_travel = p[0], travel
            point = (pose @ [*p, 1])[:2]
            normal = pose[:2, :2] @ n
            if self.pending is None or np.linalg.norm(point - self.pending[0]) > 2.2:
                self.pending = point, normal, t
                self.seen = 1
            else:
                old, old_normal, _ = self.pending
                normal = 0.7 * old_normal + 0.3 * normal
                self.pending = 0.68 * old + 0.32 * point, normal / np.linalg.norm(normal), t
                self.seen += 1
        if self.pending is None:
            return False
        point, normal, last_seen = self.pending
        if (t - last_seen > (6.5 if self.last_range <= 6.0 else 3.1)
                or travel - self.last_travel > self.last_range + 3.0):
            self.pending = None
            return False
        nose = (pose @ [NOSE, 0, 1])[:2]
        to_gate = float(normal @ (point - nose))
        side = np.array([-normal[1], normal[0]]) @ (point - nose)
        if to_gate <= 0 and self.seen >= 2 and abs(side) < 2.1 and pose[:2, 0] @ normal > 0.55:
            self.pending = None
            self.crossed_at = travel
            self.debug_events.append({'t_s': t, 'observations': self.seen, 'travel_m': travel})
            return True
        return False

    def can_bridge(self, t, travel):
        return (self.pending is not None and self.seen >= 4 and self.last_range <= 6.
                and t - self.pending[2] <= 6.5 and travel - self.last_travel <= self.last_range + 3.)


class SkidpadGuide:
    """Track the published figure eight, aligning the circles to observed cones."""

    radius = 9.125

    def __init__(self):
        self.origin = None
        self.normal = None
        self.center = None
        self.angle = None
        self.phase = 0.0
        self.turn = -1
        self.completed = []

    def update(self, pose, detections, gate, correction, t=None):
        if self.origin is None:
            self.normal = pose[:2, 0].copy()
            self.origin = (pose @ [NOSE + 15, 0, 1])[:2]
        elif correction is not None:
            self.origin = (correction @ [*self.origin, 1])[:2]
            self.normal = correction[:2, :2] @ self.normal
            if self.center is not None:
                self.center = (correction @ [*self.center, 1])[:2]
        if self.center is None:
            if gate is not None:
                observed = (pose @ [*gate[0], 1])[:2]
                if np.linalg.norm(observed - self.origin) < 2.4:
                    self.origin = 0.50 * self.origin + 0.50 * observed
            if self.normal @ (self.origin - pose[:2, 2]) > 0.15:
                return False
            self.center = self.origin + self.turn * self.radius * self.left
        if self.turn == 0:
            return True
        self.fit_center(pose, detections)
        if gate is not None and self.phase > 5.0:
            observed = (pose @ [*gate[0], 1])[:2]
            tangent = self.center - self.turn * self.radius * self.left
            delta = observed - tangent
            if np.linalg.norm(delta) < 4.0:
                # Orange cones specify the shared tangent more directly than the partially visible arcs.
                self.center += 0.48 * delta
        radial = pose[:2, 2] - self.center
        angle = atan2(self.normal @ radial, -self.turn * (self.left @ radial))
        if self.angle is not None:
            advance = (angle - self.angle + pi) % (2 * pi) - pi
            self.phase += float(np.clip(advance, -0.10, 0.22))
        self.angle = angle
        if self.phase >= 2 * pi - 0.16 and angle >= -0.13 and pose[:2, 0] @ self.normal > 0.75:
            self.completed.append('right' if self.turn < 0 else 'left')
            self.phase -= 2 * pi
            if len(self.completed) in (2, 4):
                self.origin = self.center - self.turn * self.radius * self.left
                self.turn = 1 if self.turn < 0 else 0
                self.center = self.origin + self.turn * self.radius * self.left
                self.phase = 0.
                self.angle = None
        return self.turn == 0

    @property
    def left(self):
        return self.normal[::-1] * [-1, 1]

    def find_gate(self, observations, pose):
        if self.normal is None:
            return VisualGate.pair(observations)
        longitudinal = pose[:2, :2].T @ self.normal
        if longitudinal[0] < 0.65:
            return None
        axes = np.column_stack((longitudinal, longitudinal[::-1] * [-1, 1]))
        result = VisualGate.pair([axes.T @ point for point in observations], aligned=True)
        if result is not None:
            point, normal = result
            return axes @ point, axes @ normal
        return None

    def fit_center(self, pose, detections):
        blue_radius = 10.625 if self.turn < 0 else 7.625
        radii = {'blue': blue_radius, 'yellow': 18.25 - blue_radius}
        points, targets, weights = [], [], []
        for box in detections:
            if box.label not in radii or box.position is None or box.score < 0.4:
                continue
            if not 2.5 <= box.position[0] <= 11:
                continue
            point = (pose @ [*box.position, 1])[:2]
            radius = radii[box.label]
            if abs(radius - np.linalg.norm(self.center - point)) < 3.2:
                points.append(point)
                targets.append(radius)
                weights.append(box.score / (0.85 + 0.075 * box.position[0]))
        if len(points) < 3:
            return
        points, targets, weights = map(np.asarray, (points, targets, weights))
        candidates = [self.center]
        # Two cone positions and their prescribed radii yield up to two centers.
        for i, j in combinations(range(len(points)), 2):
            chord = points[j] - points[i]
            length = np.linalg.norm(chord)
            first, second = targets[i], targets[j]
            if not max(1.3, abs(first - second)) < length < first + second:
                continue
            unit = chord / length
            x = (first**2 - second**2 + length**2) / (2 * length)
            y = np.sqrt(max(0., first**2 - x**2))
            midpoint = points[i] + x * unit
            normal = unit[::-1] * [-1, 1]
            candidates.extend((midpoint - y * normal, midpoint + y * normal))
        candidates = np.asarray(candidates)
        shift = np.linalg.norm(candidates - self.center, axis=1)
        errors = np.abs(np.linalg.norm(candidates[:, None, :] - points[None, :, :], axis=2) - targets)
        scores = np.maximum(0., 1. - (errors / 0.90)**2) @ weights - 0.20 * shift
        scores[shift > 3.2] = -np.inf
        best = int(np.argmax(scores))
        if np.count_nonzero(errors[best] < 0.65) >= 3:
            delta = candidates[best] - self.center
            self.center += delta * min(0.55, 0.48 / max(shift[best], 0.01))

    def target(self, pose, speed):
        if self.origin is None:
            return None
        location = pose[:2, 2]
        lookahead = float(np.clip(3.2 + 0.26 * speed, 3.2, 4.3))
        if self.turn == 0:
            point = self.origin + (self.normal @ (location - self.origin) + lookahead) * self.normal
        elif self.center is None:
            remaining = self.normal @ (self.origin - location)
            # Preview the bend ahead of the vehicle origin so the front axle enters the circle on line.
            preview = 1.65
            angle = max(0.0, lookahead + preview - remaining) / self.radius
            center = self.origin - preview * self.normal + self.turn * self.radius * self.left
            point = (self.point_on_circle(center, self.turn, angle) if angle > 0
                     else self.origin + (lookahead - remaining) * self.normal)
        else:
            angle = (0. if self.angle is None else self.angle) + lookahead / self.radius
            center, turn = self.center, self.turn
            if len(self.completed) in (1, 3) and self.phase > 2 * pi - 1.0 and angle > 0:
                tangent = self.center - self.turn * self.radius * self.left
                if self.turn > 0:
                    point = tangent + angle * self.radius * self.normal
                    return tuple(pose[:2, :2].T @ (point - location))
                turn = 1
                center = tangent + self.radius * self.left
            point = self.point_on_circle(center, turn, angle)
            if turn == self.turn:
                inset = 0.25 * sin(angle / 2)**2
                if not self.completed and self.phase < 0.65:
                    inset += 0.65 * (1 - self.phase / 0.65)
                point += inset * (center - point) / self.radius
        return tuple(pose[:2, :2].T @ (point - location))

    def point_on_circle(self, center, turn, angle):
        return center + self.radius * (sin(angle) * self.normal - turn * cos(angle) * self.left)


class Mission:
    def __init__(self, name, verified_skidpad=False):
        self.name = name
        self.lap_goal = {'acceleration': 1, 'autocross': 1, 'trackdrive': 10, 'skidpad': 4}[name]
        self.gate = VisualGate()
        self.state = 'approach'
        self.travel = 0.
        self.laps = 0
        self.finish_travel = None
        self.standstill_since = None
        self.skidpad = None
        if name == 'skidpad':
            self.skidpad = SkidpadPath(VisualGate.pair) if verified_skidpad else SkidpadGuide()

    @property
    def finished(self):
        return self.state == 'AS Finished'

    @property
    def holding(self):
        return self.state in ('braking', 'AS Finished')

    def override(self, steering, sign):
        if self.holding:
            return 0, steering, 1
        return None

    def update(self, t, pose, motion, detections, speed, correction=None):
        if motion is not None:
            self.travel += max(0, float(motion[0, 2]))
        if correction is not None:
            self.gate.shift(correction)
        if self.state == 'AS Finished':
            return
        if self.state == 'braking':
            if speed <= 0.18:
                self.standstill_since = t if self.standstill_since is None else self.standstill_since
                if t - self.standstill_since >= 0.75:
                    self.state = 'AS Finished'
            else:
                self.standstill_since = None
            return
        if self.state == 'exit':
            if self.travel - self.finish_travel >= 2.4:
                self.state = 'braking'
            return
        if pose is None:
            return
        orange = [np.asarray(box.position) for box in detections
                  if box.label in ('large_orange', 'orange') and box.position is not None
                  and 1.6 < box.position[0] < 17 and box.score >= 0.29]
        gate = (self.skidpad.find_gate(orange, pose) if self.skidpad is not None
                else self.gate.pair(orange))
        if self.name == 'acceleration' and self.travel < 40:
            # Staging starts just behind the line, whose markers are outside the forward field of view.
            return
        crossing = self.gate.step(gate, pose, t, self.travel)
        if self.skidpad is not None:
            finished = self.skidpad.update(pose, detections, gate, correction, t=t)
            self.laps = len(self.skidpad.completed)
            if self.skidpad.center is not None:
                self.state = 'driving'
            if not finished:
                return
        elif not crossing:
            return
        elif self.state == 'approach' and self.name != 'acceleration':
            self.state = 'driving'
            return
        else:
            self.laps += 1
            if self.laps < self.lap_goal:
                return
        self.finish_travel = self.travel
        self.state = 'exit'


class Demonstration:
    """Exercise the inspection motion sequence using the available virtual brake."""

    skidpad = None
    laps = 0

    def __init__(self):
        self.state = 'steering_left'
        self.travel = 0.
        self.second_start = None
        self.standstill_since = None

    @property
    def finished(self):
        return self.state == 'standstill_after_brake_request'

    @property
    def holding(self):
        return self.state not in ('driving', 'second_drive')

    def update(self, t, pose, motion, detections, speed, correction=None):
        if self.state.startswith('steering_'):
            if t >= 3:
                self.state = 'driving'
            elif t >= 2:
                self.state = 'steering_center'
            elif t >= 1:
                self.state = 'steering_right'
            return
        if motion is not None:
            self.travel += max(0., float(motion[0, 2]))
        if self.state == 'driving' and self.travel >= 12:
            self.state = 'service_brake'
        elif self.state == 'second_drive' and self.travel - self.second_start >= 12:
            self.state = 'emergency_brake'
        elif self.state in ('service_brake', 'emergency_brake'):
            if speed > 0.18:
                self.standstill_since = None
                return
            self.standstill_since = t if self.standstill_since is None else self.standstill_since
            if t - self.standstill_since >= 0.75:
                if self.state == 'service_brake':
                    self.second_start = self.travel
                    self.state = 'second_drive'
                    self.standstill_since = None
                else:
                    self.state = 'standstill_after_brake_request'

    def override(self, steering, sign):
        positions = {'steering_left': 0.45 * sign, 'steering_right': -0.45 * sign}
        if self.holding:
            return 0, positions.get(self.state, 0), 1
        return None
