"""Cone detector adapter and one-to-one IoU scoring at a fixed confidence."""

from __future__ import annotations

from ast import literal_eval
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from common import configure


CONE_COLORS = {
    'blue': (255, 124, 45), 'yellow': (35, 222, 255), 'orange': (30, 151, 255),
    'large_orange': (22, 77, 255), 'unknown': (220, 220, 220),
}


def cone_label(name):
    name = name.lower().strip().replace('-', '_').replace(' ', '_')
    if 'orange' in name:
        return 'large_orange' if ('big' in name or 'large' in name) else 'orange'
    if 'blue' in name:
        return 'blue'
    if 'yellow' in name:
        return 'yellow'
    if 'unknown' in name or name == 'cone':
        return 'unknown'
    return None


@dataclass
class Box:
    label: str
    xyxy: tuple
    score: float = 1.0
    position: tuple | None = None


def read_bgr(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Unable to decode image: {path}')
    return image


class Detector:
    def __init__(self, weights, conf, size, device, merge_orange):
        self.weights = Path(weights)
        if not self.weights.is_file():
            raise FileNotFoundError(self.weights)
        configure()
        import torch
        from ultralytics import YOLO
        self.model = YOLO(str(self.weights), task='detect')
        self.conf = conf
        self.size = size or 640
        is_onnx = self.weights.suffix.lower() == '.onnx'
        if is_onnx:
            from onnxruntime import InferenceSession, SessionOptions
            options = SessionOptions()
            options.intra_op_num_threads = 2
            session = InferenceSession(str(self.weights), sess_options=options, providers=['CPUExecutionProvider'])
            shape = session.get_inputs()[0].shape[-2:]
            if all(isinstance(dimension, int) for dimension in shape):
                if size is not None and list(shape) != [size, size]:
                    raise ValueError(f'{self.weights.name} requires a fixed ONNX input of {shape[0]} × {shape[1]}.')
                self.size = shape
        self.device = ('cpu' if is_onnx
                       else device or ('0' if torch.cuda.is_available() else 'cpu'))
        self.merge_orange = merge_orange
        self.names = {}

    def __call__(self, image):
        start = perf_counter()
        result = self.model.predict(image, conf=self.conf, imgsz=self.size,
                                    device=self.device, verbose=False)[0]
        ms = (perf_counter() - start) * 1000
        self.names = {i: cone_label(name) for i, name in result.names.items()}
        if not {'blue', 'yellow'}.issubset(self.names.values()):
            raise ValueError(f'Weights must expose identifiable blue and yellow cone labels: {result.names}')
        output = []
        for x0, y0, x1, y1, score, index in result.boxes.data.cpu().numpy():
            label = self.names.get(int(index))
            if self.merge_orange and label == 'large_orange':
                label = 'orange'
            if label is not None:
                output.append(Box(label, (float(x0), float(y0), float(x1), float(y1)), float(score)))
        return output, ms


class OnnxConeDetector:
    """Run an Ultralytics YOLOv8 FP32 export without loading PyTorch in the controller."""

    def __init__(self, weights, conf, size, provider='cpu', device_id=0, threads=4):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        provider_names = {'cpu': 'CPUExecutionProvider', 'cuda': 'CUDAExecutionProvider',
                          'directml': 'DmlExecutionProvider'}
        selected = provider_names[provider]
        if selected not in ort.get_available_providers():
            raise RuntimeError(f'The requested ONNX Runtime provider {selected} is unavailable.')
        providers = ['CPUExecutionProvider']
        if provider == 'cuda':
            dll_path = Path(sys.prefix) / 'Lib/site-packages/torch/lib'
            ort.preload_dlls(directory=str(dll_path))
            providers.insert(0, (selected, {
                'device_id': device_id,
                'use_tf32': 0, 'cudnn_conv_algo_search': 'HEURISTIC', 'cudnn_conv_use_max_workspace': 0,
                'arena_extend_strategy': 'kSameAsRequested', 'gpu_mem_limit': 768 * 1024**2,
            }))
        if provider == 'directml':
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers.insert(0, (selected, {'device_id': device_id}))
        self.session = ort.InferenceSession(str(weights), sess_options=options, providers=providers)
        if selected not in self.session.get_providers():
            raise RuntimeError(f'ONNX Runtime could not initialize {selected}.')
        model = self.session.get_modelmeta().custom_metadata_map
        self.names = {i: cone_label(name) for i, name in literal_eval(model['names']).items()}
        self.stride = int(model.get('stride', '32'))
        shape = self.session.get_inputs()[0].shape
        if all(isinstance(dim, int) for dim in shape[-2:]):
            raise ValueError('Use a dynamic YOLOv8 export to preserve rectangular inference.')
        self.input_name = self.session.get_inputs()[0].name
        self.conf, self.size = conf, size

    def __call__(self, image):
        start = perf_counter()
        height, width = image.shape[:2]
        scale = self.size / max(height, width)
        w, h = round(width * scale), round(height * scale)
        gap_x, gap_y = (self.size - w) % self.stride, (self.size - h) % self.stride
        left, top = gap_x // 2, gap_y // 2
        rgb = cv2.cvtColor(cv2.resize(image, (w, h)), cv2.COLOR_BGR2RGB)
        padded = cv2.copyMakeBorder(rgb, top, gap_y - top, left, gap_x - left,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        frame = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / 255.
        predictions, = self.session.run(None, {self.input_name: frame})
        rows = predictions[0].T
        scores = rows[:, 4:].max(axis=1)
        keep = scores > self.conf
        scores = scores[keep]
        boxes = rows[keep, :4].copy()
        classes = rows[keep, 4:].argmax(axis=1)
        boxes[:, :2] -= boxes[:, 2:4] / 2
        selected = cv2.dnn.NMSBoxesBatched(boxes.tolist(), scores.tolist(), classes.tolist(), self.conf, 0.7)
        detections = []
        for index in np.asarray(selected).reshape(-1)[:300]:
            label = self.names[int(classes[index])]
            if label is not None:
                x, y, bw, bh = boxes[index]
                xyxy = np.clip((np.array([x, y, x + bw, y + bh]) - [left, top, left, top]) / scale,
                               0, [width, height, width, height])
                detections.append(Box(label, tuple(xyxy), float(scores[index])))
        return detections, (perf_counter() - start) * 1000


def iou(a, b):
    x0, y0 = np.maximum(a[:2], b[:2])
    x1, y1 = np.minimum(a[2:], b[2:])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


class BoxScore:
    def __init__(self):
        self.counts = defaultdict(Counter)
        self.range_counts = defaultdict(Counter)
        self.position_errors = []
        self.scored_frames = 0

    def update(self, detections, truth):
        self.scored_frames += 1
        available = set(range(len(truth)))
        for box in sorted(detections, key=lambda d: -d.score):
            candidates = [(iou(box.xyxy, truth[i].xyxy), i) for i in available
                          if box.label == truth[i].label]
            overlap, index = max(candidates, default=(0, -1))
            if overlap < 0.5:
                self.counts[box.label]['fp'] += 1
                continue
            available.remove(index)
            self.counts[box.label]['tp'] += 1
            self._range_update(truth[index], 'tp')
            if box.position is not None and truth[index].position is not None:
                self.position_errors.append(np.asarray(box.position) - truth[index].position)
        for i in available:
            self.counts[truth[i].label]['fn'] += 1
            self._range_update(truth[i], 'fn')

    def _range_update(self, box, outcome):
        if box.position is None:
            return
        distance = np.linalg.norm(box.position)
        band = '0–8 m' if distance < 8 else '8–16 m' if distance < 16 else '16+ m'
        self.range_counts[band][outcome] += 1

    def summary(self):
        def result(counts):
            tp, fp, fn = (counts[key] for key in ('tp', 'fp', 'fn'))
            return {'tp': tp, 'fp': fp, 'fn': fn,
                    'precision': tp / (tp + fp) if tp + fp else None,
                    'recall': tp / (tp + fn) if tp + fn else None}

        errors = np.asarray(self.position_errors).reshape(-1, 2)
        return {
            'scored_frames': self.scored_frames, 'iou_threshold': 0.5,
            'overall': result(sum(self.counts.values(), Counter())),
            'blue_yellow': result(self.counts['blue'] + self.counts['yellow']),
            'by_class': {key: result(value) for key, value in sorted(self.counts.items())},
            'recall_by_range': {key: {'matched': val['tp'], 'visible': val['tp'] + val['fn'],
                                      'recall': val['tp'] / (val['tp'] + val['fn'])}
                                for key, val in self.range_counts.items()},
            'position_matches': len(errors),
            'position_rmse_m': float(np.sqrt(np.mean(np.sum(errors ** 2, axis=1)))) if len(errors) else None,
            'forward_mae_m': float(np.abs(errors[:, 0]).mean()) if len(errors) else None,
            'lateral_mae_m': float(np.abs(errors[:, 1]).mean()) if len(errors) else None,
        }


def draw_boxes(image, boxes):
    for box in boxes:
        x0, y0, x1, y1 = map(int, box.xyxy)
        color = CONE_COLORS[box.label]
        text = f'{box.label} {box.score:.2f}'
        if box.position is not None:
            text += f' | {box.position[0]:.1f} m'
        cv2.rectangle(image, (x0, y0), (x1, y1), color, 2)
        cv2.putText(image, text, (x0, max(15, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
