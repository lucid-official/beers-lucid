"""skip_init on the CPU still makes the whole uninitialised model resident; on Metal it does not."""

import ctypes, os, sys
import lucid.nn as nn
from lucid.nn.utils import skip_init


class Usage(
    ctypes.Structure
):  # rusage_info_v4: uuid, then uint64 fields; the 8th is phys_footprint
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (f"f{i}", ctypes.c_uint64) for i in range(60)
    ]


def footprint() -> float:
    u = Usage()
    ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(
        os.getpid(), 4, ctypes.byref(u)
    )
    return u.f7 / 2**20


for device in ("metal", "cpu"):
    before = footprint()
    m = skip_init(nn.Linear, 16384, 16384, bias=False, device=device)
    print(
        f"{device:<6} 1024 MiB of parameters, footprint grew by {footprint() - before:.0f} MiB"
    )
