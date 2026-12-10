"""Send live stereo and IMU through the Stereolabs simulator streamer."""

import ctypes as ct

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


OPTICAL_FROM_BODY = Rotation.from_matrix([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])


# Stereolabs zed-isaac-sim bbe5902: include/types_c.h and zed_interface_loader.hpp.
class StreamingParameters(ct.Structure):
    _fields_ = [
        ('mode', ct.c_int), ('imu_to_camera_rotation', ct.c_float * 4),
        ('imu_to_camera_translation', ct.c_float * 3), ('width', ct.c_int), ('height', ct.c_int),
        ('codec', ct.c_int), ('port', ct.c_ushort), ('fps', ct.c_int), ('serial', ct.c_int),
        ('alpha', ct.c_bool), ('input_format', ct.c_int), ('verbose', ct.c_bool),
        ('transport', ct.c_int), ('bitrate', ct.c_int), ('chunk_size', ct.c_ushort),
        ('gop_size', ct.c_int), ('gpu_input', ct.c_bool), ('stream_depth', ct.c_bool),
        ('depth_width', ct.c_int), ('depth_height', ct.c_int), ('depth_bitrate', ct.c_int),
    ]


class Sender:
    def __init__(self, library, width, height, port, serial, imu_to_camera=None,
                 imu_rotation_wxyz=(1., 0., 0., 0.)):
        self.size = (width, height)
        self.lib = ct.CDLL(str(library.resolve()))
        self.lib.init_streamer.argtypes = [ct.c_int, ct.POINTER(StreamingParameters)]
        self.lib.init_streamer.restype = ct.c_int
        self.lib.stream_yuv.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_longlong, *([ct.c_float] * 7)]
        self.lib.stream_yuv.restype = ct.c_int
        self.lib.close_streamer.argtypes = [ct.c_int]
        self.lib.close_streamer.restype = None
        parameters = StreamingParameters()
        parameters.mode = 2 if imu_to_camera is not None else 1
        if imu_to_camera is not None:
            self.lib.ingest_imu.argtypes = [ct.c_int, ct.c_longlong, *([ct.c_float] * 6)]
            self.lib.ingest_imu.restype = ct.c_int
            parameters.imu_to_camera_translation[:] = imu_to_camera * 1000  # Simulator ABI expects mm.
        parameters.imu_to_camera_rotation[:] = imu_rotation_wxyz
        parameters.width, parameters.height = width, height
        parameters.codec, parameters.input_format = 1, 2
        parameters.port, parameters.fps, parameters.serial = port, 30, serial
        parameters.alpha, parameters.transport = True, 1
        parameters.bitrate, parameters.chunk_size, parameters.gop_size = 8000, 4096, -1
        status = self.lib.init_streamer(1, ct.byref(parameters))
        if status:
            raise RuntimeError(f'ZED simulator init_streamer returned {status}.')

    def send(self, images, timestamp, imu, maps=None):
        # The official IPC node passes packed RGBA8 eye buffers to stream_yuv.
        if maps is not None:
            images = [cv2.remap(eye, *eye_map, cv2.INTER_LINEAR) for eye, eye_map in zip(images, maps)]
        left, right = (cv2.cvtColor(eye if eye.shape[1::-1] == self.size
                                    else cv2.resize(eye, self.size, interpolation=cv2.INTER_LINEAR),
                                    cv2.COLOR_BGR2RGBA) for eye in images)
        status = self.lib.stream_yuv(1, left.ctypes.data, right.ctypes.data, timestamp, *imu)
        if status > 0:
            raise RuntimeError(f'ZED simulator stream_yuv returned {status}.')
        return status

    def send_imu(self, timestamp, angular_velocity_deg_s, acceleration_m_s2):
        status = self.lib.ingest_imu(1, timestamp, *angular_velocity_deg_s, *acceleration_m_s2)
        if status != 0:
            raise RuntimeError(f'ZED simulator ingest_imu returned {status}.')

    def close(self):
        self.lib.close_streamer(1)

def sdk_reprojection(camera, optics):
    """Match the SDK's stock parallel pinhole geometry without overriding its calibration."""
    if not np.allclose(optics['stereo_rotation_vector'], 0, atol=1e-6) or not np.allclose(
            optics['stereo_translation_m'], [camera['baseline'], 0, 0], atol=1e-5, rtol=0):
        raise ValueError('Reprojection requires the same parallel stereo baseline as the FSDS recording.')
    grid_x, grid_y = np.meshgrid(np.arange(optics['width'], dtype=np.float32),
                                 np.arange(optics['height'], dtype=np.float32))
    maps = []
    for side in ('left', 'right'):
        eye = optics[side]
        if not np.allclose(eye['distortion'], 0, atol=1e-6):
            raise ValueError('Reprojection requires a stock pinhole camera with no distortion.')
        x = camera['fx'] * (grid_x - eye['cx']) / eye['fx'] + camera['cx']
        y = camera['fy'] * (grid_y - eye['cy']) / eye['fy'] + camera['cy']
        if x.min() < 0 or y.min() < 0 or x.max() > camera['width'] - 1 or y.max() > camera['height'] - 1:
            raise ValueError('The SDK profile has rays outside the recorded FSDS field of view.')
        maps.append(cv2.convertMaps(x, y, cv2.CV_16SC2))
    return maps
