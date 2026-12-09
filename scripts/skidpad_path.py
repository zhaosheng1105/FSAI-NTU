"""Skidpad tracking and lap validation in the estimated run frame."""

from math import pi

import numpy as np

from ddt_course import NOSE


class SkidpadPath:
    radius = 9.125
    arc_samples = 230
    entry_samples = 84

    def __init__(self, gate_pair):
        self.gate_pair = gate_pair
        self.origin = self.normal = self.center = None
        self.completed = []
        self.crossings = []
        self.turn = -1
        self.phase = 0.
        self.cursor = None
        self.previous_nose = None
        self.gate_samples = []
        self.path = None
        self.fixed_reference = False
        self.arc_inset = 0.

    def set_reference(self, origin, arc_inset=0.):
        self.origin = origin.copy()
        self.normal = np.array([1., 0.])
        self.fixed_reference = True
        self.arc_inset = arc_inset

    @property
    def left(self):
        return self.normal[::-1] * [-1, 1]

    def find_gate(self, observations, pose):
        return self.gate_pair(observations)

    def update(self, pose, detections, gate, correction, t=None):
        location = pose[:2, 2]
        if self.origin is None:
            self.normal = pose[:2, 0].copy()
            self.origin = (pose @ [NOSE + 15., 0., 1.])[:2]
        elif correction is not None:
            self.origin = (correction @ [*self.origin, 1.])[:2]
            self.normal = correction[:2, :2] @ self.normal
            self.gate_samples = [(correction @ [*point, 1.])[:2] for point in self.gate_samples]
        if self.path is None:
            remaining = self.normal @ (self.origin - location)
            if gate is not None and pose[:2, 0] @ self.normal > 0.95:
                point = (pose @ [*gate[0], 1.])[:2]
                if np.linalg.norm(point - self.origin) <= 0.95:
                    self.gate_samples.append(point)
            if remaining > 7.5:
                return False
            if len(self.gate_samples) >= 3 and not self.fixed_reference:
                offset = np.median(self.gate_samples, axis=0) - self.origin
                lateral = np.clip(self.left @ offset, -0.35, 0.35)
                longitudinal = np.clip(self.normal @ offset, -0.25, 0.25)
                self.origin += longitudinal * self.normal + lateral * self.left
            self.build_path()
        local = np.array([self.normal @ (location - self.origin), self.left @ (location - self.origin)])
        start = 0 if self.cursor is None else max(0, self.cursor - 4)
        stop = self.entry_samples if self.cursor is None else min(len(self.path), self.cursor + 22)
        error = self.path[start:stop] - local
        self.cursor = start + int(np.argmin(np.einsum('ij,ij->i', error, error)))
        nose = location + NOSE * pose[:2, 0] - self.origin
        signed = float(self.normal @ nose)
        expected = self.entry_samples + (len(self.completed) + 1) * self.arc_samples
        if (len(self.completed) < 4 and self.previous_nose is not None and self.previous_nose < 0 <= signed
                and abs(self.cursor - expected) <= 15 and abs(self.left @ nose) <= 1.35
                and pose[:2, 0] @ self.normal > 0.72):
            side = 'right' if len(self.completed) < 2 else 'left'
            self.completed.append(side)
            self.crossings.append({'t_s': t, 'side': side, 'direction_cosine': float(pose[:2, 0] @ self.normal)})
        self.previous_nose = signed
        traveled = max(0, self.cursor - self.entry_samples)
        self.phase = (traveled % self.arc_samples) * 2 * pi / self.arc_samples
        self.center = self.origin if self.cursor >= self.entry_samples - 10 else None
        self.turn = 0 if len(self.completed) == 4 else (1 if self.cursor >= self.entry_samples + 2 * self.arc_samples else -1)
        return len(self.completed) == 4

    def build_path(self):
        entry = np.column_stack((np.linspace(-21., 0., self.entry_samples, endpoint=False),
                                 np.zeros(self.entry_samples)))
        angle = np.linspace(0., 2 * pi, self.arc_samples, endpoint=False)
        inset = self.arc_inset * np.clip((1. - np.cos(angle)) / 0.24, 0., 1.)
        forward = (self.radius - inset) * np.sin(angle)
        lateral = self.radius - (self.radius - inset) * np.cos(angle)
        right = np.column_stack((forward, -lateral))
        left = np.column_stack((forward, lateral))
        exit_lane = np.column_stack((np.arange(0., 25.25, 0.25), np.zeros(101)))
        self.path = np.vstack((entry, right, right, left, left, exit_lane))

    def target(self, pose, speed):
        location = pose[:2, 2]
        lookahead = float(np.clip(3.1 + 0.35 * speed, 3.1, 4.3))
        if self.cursor is None:
            along = self.normal @ (location - self.origin)
            point = self.origin + (along + lookahead) * self.normal
        else:
            index = min(len(self.path) - 1, self.cursor + round(lookahead / 0.25))
            forward, leftward = self.path[index]
            point = self.origin + forward * self.normal + leftward * self.left
        return tuple(pose[:2, :2].T @ (point - location))
