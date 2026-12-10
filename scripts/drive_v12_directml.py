"""Run the tagged v1.2 controller with the same detector as the Gen3 comparison."""

import os
from pathlib import Path
import runpy
import sys

import vision_detection


def directml_detector(weights, conf, size, device, merge_orange):
    return vision_detection.OnnxConeDetector(weights, conf, size, 'directml', int(os.environ['FSAI_DML_DEVICE']))


if __name__ == '__main__':
    tagged_driver = Path(os.environ['FSAI_BASELINE_DRIVER'])
    vision_detection.Detector = directml_detector
    sys.path.insert(0, str(tagged_driver.parent))
    runpy.run_path(str(tagged_driver), run_name='__main__')
