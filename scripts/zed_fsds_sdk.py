"""Load the ZED SDK receiver and validate its virtual camera calibration."""

import os
from pathlib import Path
import sys

import numpy as np

from zed_fsds_stream import OPTICAL_FROM_BODY


def load_sdk(vendor):
    bin_dir = vendor / 'sdk_payload/app/bin'
    if not bin_dir.is_dir():
        sdk_root = os.environ.get('ZED_SDK_ROOT_DIR') or str(Path(os.environ['ProgramFiles(x86)']) / 'ZED SDK')
        bin_dir = Path(sdk_root) / 'bin'
    if not (bin_dir / 'sl_zed64.dll').is_file():
        raise FileNotFoundError(f'ZED SDK receiver DLL not found in {bin_dir}.')
    torch_dir = Path(sys.prefix) / 'Lib/site-packages/torch/lib'
    if (vendor / 'sdk_python').is_dir():
        sys.path.insert(0, str(vendor / 'sdk_python'))
    dll_paths = [str(path) for path in (bin_dir, torch_dir) if path.is_dir()]
    os.environ['PATH'] = os.pathsep.join([*dll_paths, os.environ.get('PATH', '')])
    handles = [os.add_dll_directory(path) for path in dll_paths]
    import pyzed.sl as sl
    return sl, handles


def check_calibration(zed, calibration, optics):
    information = zed.get_camera_information()
    cfg = information.camera_configuration
    intrinsics = cfg.calibration_parameters_raw.left_cam
    dimensions = (cfg.resolution.width, cfg.resolution.height)
    baseline = cfg.calibration_parameters.get_camera_baseline()
    if dimensions != (calibration['width'], calibration['height']):
        raise RuntimeError(f'The SDK opened image dimensions {dimensions}, different from the source.')
    expected = [calibration[key] for key in ('fx', 'fy', 'cx', 'cy', 'baseline')]
    actual = [intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy, baseline]
    if optics is not None:
        if information.serial_number != optics['serial']:
            raise RuntimeError('The SDK opened a different virtual camera than the optics profile.')
        for side in ('left', 'right'):
            intr = getattr(cfg.calibration_parameters_raw, side + '_cam')
            expected_eye = optics[side]
            fields = ('fx', 'fy', 'cx', 'cy')
            if (not np.allclose([getattr(intr, field) for field in fields],
                                [expected_eye[field] for field in fields], atol=0.01, rtol=0)
                    or not np.allclose(intr.disto, expected_eye['distortion'], atol=1e-6, rtol=0)):
                raise RuntimeError(f'The SDK {side} intrinsics differ from the reprojection profile.')
        stereo = cfg.calibration_parameters_raw.stereo_transform
        translation = OPTICAL_FROM_BODY.apply(stereo.get_translation().get())
        if (not np.allclose(stereo.get_rotation_vector(), 0, atol=1e-6)
                or not np.allclose(translation, optics['stereo_translation_m'], atol=1e-5, rtol=0)):
            raise RuntimeError(f'The SDK stereo extrinsics differ from the reprojection profile: {translation}.')
    print(f'ZED camera {information.camera_model}, {dimensions}, calibration {actual}.', flush=True)
    matches = np.allclose(actual, expected, rtol=0.005, atol=0.0005)
    if not matches:
        raise RuntimeError(f'The SDK did not apply the requested FSDS calibration: expected {expected}.')
    return {'model': str(information.camera_model), 'width': dimensions[0], 'height': dimensions[1],
            'calibration_matches_source': bool(matches),
            **dict(zip(('fx', 'fy', 'cx', 'cy', 'baseline_m'), actual))}
