"""Rule-based FS-AI test fixtures and an independent simulated race observer."""

from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np


EVENTS = ('acceleration', 'skidpad', 'autocross', 'trackdrive', 'demonstration')
# Timing reference offsets of the virtual car, in metres forward of the pawn origin.
# The packaged ADS-DV does not expose scrutineering measurement points over RPC.
AXLE = 0.80
NOSE = 1.65


@dataclass
class Course:
    event: str
    width: float
    cones: list
    path: np.ndarray
    start: float
    finish: float
    closed: bool
    expected: int
    stop_limit: float
    staged_reference: float
    stand_off: float


def gate(x, half, offset=0.65):
    return [('big_orange', x + shift, y)
            for shift in (-offset, offset) for y in (-half, half)]


def stadium(x1, x2, radius):
    samples = int(2 * (x2 - x1))
    bottom = np.column_stack((np.linspace(x1, x2, samples, endpoint=False), np.zeros(samples)))
    theta = np.linspace(-pi / 2, pi / 2, int(2 * pi * radius), endpoint=False)
    right = np.column_stack((x2 + radius * np.cos(theta), radius + radius * np.sin(theta)))
    top = np.column_stack((np.linspace(x2, x1, samples, endpoint=False), np.full(samples, 2 * radius)))
    theta += pi
    left = np.column_stack((x1 + radius * np.cos(theta), radius + radius * np.sin(theta)))
    return np.vstack((bottom, right, top, left))


def fixture(event):
    if event == 'demonstration':
        width = 4.2
        cones = gate(42, width / 2 + 0.15)
        cones += [(label, float(x), side * width / 2)
                  for x in range(-3, 52, 3) if x != 42
                  for label, side in (('blue', 1), ('yellow', -1))]
        return Course(event, width, cones, np.array([[-4., 0.], [54., 0.]]), 42., 42.,
                      False, 0, 0., NOSE, 0.)
    if event == 'acceleration':
        start, width = NOSE + 0.30, 4.2
        finish = start + 75
        # The final straight continues for the permitted exit distance.
        cones = gate(start, width / 2 + 0.15) + gate(finish, width / 2 + 0.15)
        cones += [(label, float(x), side * width / 2)
                  for x in np.arange(start + 5, finish + 100, 5) if abs(x - finish) > 1
                  for label, side in (('blue', 1), ('yellow', -1))]
        path = np.array([[-4.0, 0.0], [finish + 106, 0.0]])
        return Course(event, width, cones, path, start, finish, False, 1, 100., NOSE, 0.30)
    if event == 'skidpad':
        radius = 9.125
        start = NOSE + 15
        centers = [(start, -radius), (start, radius)]
        cones = gate(start, 1.62)
        outer_angle = np.arange(16) * 2 * pi / 16
        for turn, (x, y) in zip((-1, 1), centers):
            inner, outer = ('yellow', 'blue') if turn < 0 else ('blue', 'yellow')
            cones.extend((inner, x + 7.625 * cos(a), y + 7.625 * sin(a)) for a in outer_angle)
            omit = set(np.argsort(abs(y + 10.625 * np.sin(outer_angle)))[:3])
            cones.extend((outer, x + 10.625 * cos(a), y + 10.625 * sin(a))
                         for i, a in enumerate(outer_angle) if i not in omit)
        for x in (*np.arange(-3, start - 3, 3), *np.arange(start + 4, start + 32, 3)):
            if abs(x - start) > 7.5:
                cones.extend((label, float(x), sign * 1.5) for label, sign in (('blue', 1), ('yellow', -1)))
        path = np.array([[-4.0, 0.0], [start + 30.0, 0.0]])
        return Course(event, 3.0, cones, path, start, start, False, 4, 25., NOSE, 15.)
    if event not in ('autocross', 'trackdrive'):
        raise ValueError(f'Unknown event {event}')
    width, start = 4.2, AXLE + 6
    # Differing layout dimensions keep the Trackdrive trial independent of Sprint.
    path = stadium(-11, 22, 11.5) if event == 'autocross' else stadium(-9, 16, 8.75)
    if event == 'autocross':
        x, y = path.T
        section = (y == 23.) & (-3 < x) & (x < 17)
        y[section] += 1.6 * (1 - np.cos((x[section] + 3) * (2 * pi / 20.)))
    tangent = np.roll(path, -1, axis=0) - np.roll(path, 1, axis=0)
    normals = tangent[:, [1, 0]] * [-1, 1] / np.linalg.norm(tangent, axis=1)[:, None]
    cones = gate(start, width / 2 + 0.12)
    for i in range(0, len(path), 6):
        x, y = path[i]
        if abs(x - start) < 1.65 and abs(y) < 1:
            continue
        for label, sign in [('blue', 1), ('yellow', -1)]:
            point = path[i] + sign * width / 2 * normals[i]
            cones.append((label, *map(float, point)))
    return Course(event, width, cones, path, start, start, True, 1 if event == 'autocross' else 10,
                  30., AXLE, 6.)


class RaceObserver:
    """Score the physical gates from simulation truth after control has chosen its command."""

    def __init__(self, course, origin):
        self.course = course
        self.origin = np.asarray(origin)
        self.start_x = course.start - origin[0]
        self.finish_x = course.finish - origin[0]
        self.gate_y = -origin[1]
        self.path = course.path - origin
        if course.closed:
            edges = np.roll(self.path, -1, axis=0) - self.path
        else:
            edges = np.diff(self.path, axis=0)
        self.edges = edges
        self.stations = np.r_[0, np.cumsum(np.linalg.norm(edges, axis=1))[:-1]]
        self.length = float(np.linalg.norm(edges, axis=1).sum())
        self.previous = None
        self.previous_station = None
        self.start_time = None
        self.laps = []
        self.skidpad_sides = []
        self.finish_time = None
        self.progress = 0.0
        self.staging = None
        self.cross_track = []
        self.outside = 0
        self.speed = 0.0
        self.stationary_since = None
        self.mid_loop_side = None
        self.last_cross_station = None

    def route_offset(self, xy):
        pose = xy - self.path[:len(self.edges)]
        fraction = np.clip(np.einsum('ij,ij->i', pose, self.edges) /
                           np.einsum('ij,ij->i', self.edges, self.edges), 0, 1)
        residual = pose - fraction[:, None] * self.edges
        index = int(np.argmin(np.einsum('ij,ij->i', residual, residual)))
        station = self.stations[index] + fraction[index] * np.linalg.norm(self.edges[index])
        return float(np.linalg.norm(residual[index])), station

    def step(self, t, pose):
        x, y, yaw = pose
        tip = np.array([x + NOSE * cos(yaw), y + NOSE * sin(yaw)])
        if self.previous is None:
            self.staging = float(self.start_x - (x + self.course.staged_reference * cos(yaw)))
        deviation, station = self.route_offset(np.asarray(pose[:2]))
        if self.course.event == 'skidpad':
            cy = 9.125 if y >= self.gate_y else -9.125
            circle_error = abs(np.hypot(x - self.start_x, y - self.gate_y - cy) - 9.125)
            if self.start_time is not None and len(self.laps) < 4:
                deviation = min(deviation, float(circle_error)) if abs(x - self.start_x) < 2 else float(circle_error)
                if abs(y - self.gate_y) > 12:
                    self.mid_loop_side = 'left' if cy > 0 else 'right'
        if self.previous_station is not None:
            increment = station - self.previous_station
            if self.course.closed:
                increment = (increment + self.length / 2) % self.length - self.length / 2
            if self.course.event != 'skidpad':
                self.progress += increment
        self.previous_station = station
        self.cross_track.append(deviation)
        self.outside += deviation > self.course.width / 2
        if self.previous is not None:
            prev_t, prev_xy, prev_tip = self.previous
            self.speed = float(np.linalg.norm(np.asarray(pose[:2]) - prev_xy) / max(t - prev_t, 0.002))
            if self.course.event == 'skidpad':
                self.progress += float(np.linalg.norm(np.asarray(pose[:2]) - prev_xy))
            self._crossings(prev_t, t, prev_tip, tip, yaw)
            if self.finish_time is not None and self.speed < 0.12:
                self.stationary_since = t if self.stationary_since is None else self.stationary_since
            else:
                self.stationary_since = None
        self.previous = t, np.array(pose[:2]), tip
        return deviation

    def _crossings(self, t0, t, prev, cur, yaw):
        if cos(yaw) < 0.15 or abs(cur[1] - self.gate_y) > self.course.width / 2 + 0.15:
            return
        line = self.start_x if self.start_time is None else self.finish_x
        if not prev[0] < line <= cur[0]:
            return
        crossing = float(t0 + (t - t0) * (line - prev[0]) / (cur[0] - prev[0]))
        if self.start_time is None:
            self.start_time = crossing
            self.last_cross_station = self.progress
        elif self.finish_time is None:
            if self.course.event == 'skidpad':
                if self.mid_loop_side is None:
                    return
                self.skidpad_sides.append(self.mid_loop_side)
                self.mid_loop_side = None
            if self.course.closed and self.progress - self.last_cross_station < 0.65 * self.length:
                return
            self.laps.append(crossing)
            self.last_cross_station = self.progress
            if len(self.laps) == self.course.expected:
                self.finish_time = crossing

    def result(self, referee_hits, own_status, cause):
        last_t, _, tip = self.previous
        completed = len(self.laps)
        stop_distance = float(tip[0] - self.finish_x) if self.finish_time is not None else None
        stopped = self.stationary_since is not None and last_t - self.stationary_since >= 0.45
        order_good = self.course.event != 'skidpad' or self.skidpad_sides == ['right', 'right', 'left', 'left']
        stop_correct = stopped and self.finish_time is not None and 0 <= stop_distance <= self.course.stop_limit
        staged = abs(self.staging - self.course.stand_off) <= 0.06
        passed = (staged and order_good and completed == self.course.expected and stop_correct
                  and referee_hits == 0 and self.outside == 0 and own_status == 'AS Finished')
        timed = None
        if self.finish_time is not None:
            timed = self.finish_time - self.start_time
            if self.course.event == 'skidpad' and len(self.laps) == 4:
                timed = ((self.laps[1] - self.laps[0]) + (self.laps[3] - self.laps[2])) / 2
        return {'event': self.course.event, 'pass_tested_checks': passed, 'end_reason': cause,
                'simulated_as_finished': own_status == 'AS Finished', 'staging_offset_m': self.staging,
                'staging_target_m': self.course.stand_off, 'expected_finish_count': self.course.expected,
                'verified_finish_count': completed, 'start_s': self.start_time, 'crossings_s': self.laps,
                'traverse_order': self.skidpad_sides, 'timed_s': timed, 'finish_s': self.finish_time,
                'stopped': stopped, 'stop_past_line_m': stop_distance, 'stop_limit_m': self.course.stop_limit,
                'cone_hits': referee_hits, 'outside_center_frames': self.outside,
                'cross_track_p95_m': float(np.percentile(self.cross_track, 95)), 'progress_m': self.progress}


class DemoObserver(RaceObserver):
    def __init__(self, course, origin):
        super().__init__(course, origin)
        self.steering = []
        self.transitions = {}

    def observe_command(self, state, command):
        self.transitions.setdefault(state, (self.progress, self.speed))
        if state in ('steering_left', 'steering_right', 'steering_center'):
            self.steering.append(float(command[1]))

    def result(self, referee_hits, own_status, cause):
        service, _ = self.transitions.get('service_brake', (None, None))
        stopped, speed = self.transitions.get('second_drive', (None, None))
        emergency, _ = self.transitions.get('emergency_brake', (None, None))
        first_stop = (service is not None and stopped is not None
                      and 10 <= service <= stopped <= 20 and speed < 0.12)
        second_distance = emergency - stopped if stopped is not None and emergency is not None else None
        second_drive = second_distance is not None and second_distance >= 10
        sweep = (bool(self.steering) and min(self.steering) < -0.25 and max(self.steering) > 0.25
                 and abs(self.steering[-1]) < 0.05)
        virtual_pass = (first_stop and second_drive and sweep and referee_hits == 0 and self.outside == 0
                        and own_status == 'standstill_after_brake_request' and self.speed < 0.12)
        return {'event': 'demonstration', 'pass_tested_checks': virtual_pass, 'end_reason': cause,
                'first_brake_at_m': service, 'first_full_stop_at_m': stopped,
                'requested_emergency_brake_at_m': emergency,
                'second_drive_distance_m': second_distance,
                'steering_request_sweep': sweep, 'final_status': own_status,
                'cone_hits': referee_hits, 'outside_center_frames': self.outside,
                'cross_track_p95_m': float(np.percentile(self.cross_track, 95)),
                'progress_m': self.progress, 'physical_ebs_verified': False}
