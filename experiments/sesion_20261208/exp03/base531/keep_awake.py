"""Hold Windows awake while the CASMI experiments are being monitored."""
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

folder = Path(__file__).resolve().parent
state_file = folder / "awake_state.json"
stop_file = folder / "release_awake"
set_state = ctypes.WinDLL("kernel32", use_last_error=True).SetThreadExecutionState
set_state.argtypes = [wintypes.DWORD]
set_state.restype = wintypes.DWORD
continuous = 0x80000000
system_required = 0x1
display_required = 0x2


def publish(status):
    state = {"pid":os.getpid(),"status":status,"utc":datetime.now(timezone.utc).isoformat()}
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(state),encoding="utf-8")
    tmp.replace(state_file)


if __name__=="__main__":
    if stop_file.exists():
        raise RuntimeError("A stop request is already present")
    try:
        while not stop_file.exists():
            if not set_state(continuous | system_required | display_required):
                raise ctypes.WinError(ctypes.get_last_error())
            publish("system_and_display_awake")
            for _ in range(15):
                if stop_file.exists():
                    break
                time.sleep(1)
    finally:
        set_state(continuous)
        publish("released")
