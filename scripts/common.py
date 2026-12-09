"""Project-local configuration; importing this module does not contact services."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.cache' / 'ultralytics'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache' / 'matplotlib'))
os.environ.setdefault('OMP_NUM_THREADS', '8')
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
os.environ.setdefault('WANDB_MODE', 'disabled')
for directory in ('results', 'runs', '.cache/ultralytics', '.cache/matplotlib'):
    (ROOT / directory).mkdir(parents=True, exist_ok=True)


def configure():
    from ultralytics import settings
    settings.update({'sync': False, 'wandb': False, 'mlflow': False,
                     'clearml': False, 'comet': False, 'neptune': False,
                     'hub': False, 'tensorboard': False})
