"""The process's physical footprint, the number Activity Monitor shows."""

import ctypes
import os
import threading
import time


class _Usage(
    ctypes.Structure
):  # rusage_info_v4: a uuid, then 64-bit fields; the 8th is phys_footprint
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (f"f{i}", ctypes.c_uint64) for i in range(60)
    ]


_LIB = ctypes.CDLL("/usr/lib/libproc.dylib")


def footprint_gb() -> float:
    usage = _Usage()
    _LIB.proc_pid_rusage(os.getpid(), 4, ctypes.byref(usage))
    return usage.f7 / 1e9


class Peak:
    """Largest footprint while the block runs; ends the process above ``limit`` GB."""

    def __init__(self, limit: float) -> None:
        self.limit, self.gb, self._on = limit, 0.0, True

    def _watch(self) -> None:
        while self._on:
            self.gb = max(self.gb, footprint_gb())
            if self.gb > self.limit:
                print(
                    f"stopped: {self.gb:.1f} GB is over the {self.limit:.0f} GB limit",
                    flush=True,
                )
                os._exit(3)
            time.sleep(0.05)

    def __enter__(self) -> "Peak":
        threading.Thread(target=self._watch, daemon=True).start()
        return self

    def __exit__(self, *_: object) -> None:
        self._on = False
