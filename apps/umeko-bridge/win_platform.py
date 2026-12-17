"""Use the running Windows build in CPython 3.11 without starting cmd.exe.

Also a PyInstaller runtime hook: setuptools can call platform.system()
before rubik.py is reached.
"""
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import sys


def _install_windows_version():
    import ctypes
    import platform

    class Version(ctypes.Structure):
        _fields_ = [('size', ctypes.c_ulong), ('major', ctypes.c_ulong),
                    ('minor', ctypes.c_ulong), ('build', ctypes.c_ulong),
                    ('platform', ctypes.c_ulong), ('service_pack', ctypes.c_wchar * 128)]

    info = Version()
    info.size = ctypes.sizeof(info)
    # platform_version can reflect kernel32.dll rather than the OS build.
    numbers = sys.getwindowsversion().platform_version
    ntdll = ctypes.WinDLL('ntdll')
    ntdll.RtlGetVersion.argtypes = [ctypes.POINTER(Version)]
    ntdll.RtlGetVersion.restype = ctypes.c_long  # NTSTATUS
    if ntdll.RtlGetVersion(ctypes.byref(info)) == 0:
        numbers = info.major, info.minor, info.build
    build_version = '.'.join(map(str, numbers))

    def _syscmd_ver(system='', release='', version='', supported_platforms=('win32', 'win16', 'dos')):
        if sys.platform not in supported_platforms:
            return system, release, version
        return 'Microsoft', 'Windows', build_version

    # Leave the client/server release tables, service pack and type to CPython.
    platform._syscmd_ver = _syscmd_ver


if sys.platform == 'win32':
    _install_windows_version()
