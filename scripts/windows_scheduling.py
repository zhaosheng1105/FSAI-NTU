"""Keep the FSDS and Gen3 workers off Windows efficiency scheduling for a run."""

import ctypes
from ctypes import wintypes
import os
import sys


PROCESS_SET_INFORMATION = 0x0200
PROCESS_QUERY_INFORMATION = 0x0400
ABOVE_NORMAL_PRIORITY_CLASS = 0x8000
PROCESS_POWER_THROTTLING = 4
POWER_THROTTLING_EXECUTION_SPEED = 1


class PowerThrottlingState(ctypes.Structure):
    _fields_ = [('version', wintypes.DWORD), ('control_mask', wintypes.DWORD), ('state_mask', wintypes.DWORD)]


def prefer_responsive_scheduling(pid=None):
    if sys.platform != 'win32':
        return
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.SetProcessInformation.argtypes = (wintypes.HANDLE, wintypes.INT, wintypes.LPVOID, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    access = PROCESS_SET_INFORMATION | PROCESS_QUERY_INFORMATION
    process = kernel.OpenProcess(access, False, os.getpid() if pid is None else pid)
    if not process:
        print('Windows scheduling hint skipped because the run process is unavailable.', file=sys.stderr)
        return
    try:
        above_normal = kernel.SetPriorityClass(process, ABOVE_NORMAL_PRIORITY_CLASS)
        state = PowerThrottlingState(1, POWER_THROTTLING_EXECUTION_SPEED, 0)
        no_throttle = kernel.SetProcessInformation(process, PROCESS_POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state))
        if not above_normal or not no_throttle:
            print('Windows could not apply all per-process scheduling hints.', file=sys.stderr)
    finally:
        kernel.CloseHandle(process)


if __name__ == '__main__':
    prefer_responsive_scheduling(int(sys.argv[1]))
