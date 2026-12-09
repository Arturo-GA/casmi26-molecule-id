"""Run one finite local CASMI calculation inside a kill-on-close Windows Job."""
import argparse
import ctypes as ct
from ctypes import wintypes as wt
from datetime import datetime, timedelta, timezone
import json
import msvcrt
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
JOBS = {
    "atlas": (365, ["exp80/run.py", "--minutes", "330", "--gib", "40"]),
    "rrc2": (60, ["exp79/run.py", "all"]),
    "fragnnet": (55, ["exp78/run_pilot.ps1", "-Minutes", "45", "-Threads", "2"]),
    "fragnnet_amplio": (165, ["exp82/run_pilot.ps1", "-Minutes", "150", "-Threads", "2", "-SealPartial"]),
    "aviso": (380, ["nocturno/cierre.py"]),
}
kernel = ct.WinDLL("kernel32", use_last_error=True)
def api(name, result, *args):
    fn = getattr(kernel, name)
    fn.restype = result
    fn.argtypes = args
    return fn

create_job = api("CreateJobObjectW", wt.HANDLE, wt.LPVOID, wt.LPCWSTR)
set_info = api("SetInformationJobObject", wt.BOOL, wt.HANDLE, ct.c_int, wt.LPVOID, wt.DWORD)
assign_job = api("AssignProcessToJobObject", wt.BOOL, wt.HANDLE, wt.HANDLE)
kill_job = api("TerminateJobObject", wt.BOOL, wt.HANDLE, wt.UINT)
close = api("CloseHandle", wt.BOOL, wt.HANDLE)
power = api("SetThreadExecutionState", wt.DWORD, wt.DWORD)

class BasicLimits(ct.Structure):
    _fields_ = [("process_time", ct.c_longlong), ("job_time", ct.c_longlong),
                ("flags", wt.DWORD), ("min_ws", ct.c_size_t), ("max_ws", ct.c_size_t),
                ("active", wt.DWORD), ("affinity", ct.c_size_t),
                ("priority", wt.DWORD), ("scheduling", wt.DWORD)]

class ExtendedLimits(ct.Structure):
    _fields_ = [("basic", BasicLimits), ("io_counters", ct.c_ulonglong * 6),
                ("process_memory", ct.c_size_t), ("job_memory", ct.c_size_t),
                ("peak_process_memory", ct.c_size_t), ("peak_job_memory", ct.c_size_t)]

def check(value):
    if not value:
        raise ct.WinError(ct.get_last_error())
    return value

def stamp():
    return datetime.now(timezone.utc)

def save(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf8")
    os.replace(tmp, path)

def supervise(name, command, seconds, folder, tick=12):
    path = folder / (name + ".json")
    with (folder / (name + ".lock")).open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        started = stamp()
        state = dict(name=name, supervisor_pid=os.getpid(), started_utc=started.isoformat(),
                     deadline_utc=(started + timedelta(seconds=seconds)).isoformat(), command=command,
                     status="starting", windows_awake=False, kill_on_close=False)
        job = None
        proc = None
        env = os.environ.copy()
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = "2"
        env.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
        try:
            job = check(create_job(None, None))
            limits = ExtendedLimits()
            limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            check(set_info(job, 9, ct.byref(limits), ct.sizeof(limits)))
            if name != "aviso":
                check(power(0x80000001))  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
                state["windows_awake"] = True
            with (folder / (name + ".log")).open("a", encoding="utf8") as log:
                print(started.isoformat(), command, file=log, flush=True)
                proc = subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                                         "--child", *command], cwd=ROOT, env=env, stdin=subprocess.PIPE,
                                        stdout=log, stderr=subprocess.STDOUT)
                # The child waits for a byte. No experiment can start before it is in this job.
                check(assign_job(job, int(proc._handle)))
                state.update(worker_pid=proc.pid, kill_on_close=True, status="running")
                save(path, state)
                proc.stdin.write(b"G")
                proc.stdin.close()
                deadline = time.monotonic() + seconds
                while proc.poll() is None:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        state["status"] = "timed_out"
                        check(kill_job(job, 124))
                        break
                    try:
                        proc.wait(timeout=min(tick, left))
                    except subprocess.TimeoutExpired:
                        state["heartbeat_utc"] = stamp().isoformat()
                        save(path, state)
                state["exit_code"] = proc.wait(timeout=10)
                if state["status"] != "timed_out":
                    state["status"] = "finished" if state["exit_code"] == 0 else "failed"
        except Exception as exc:
            state.update(status="failed", error=repr(exc))
        finally:
            if job:
                close(job)  # Windows terminates all remaining members, including grandchildren.
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
            if state["windows_awake"]:
                state["wake_release_confirmed"] = bool(power(0x80000000))
                state["windows_awake"] = False
            state["ended_utc"] = stamp().isoformat()
            save(path, state)
        return state

def child(args):
    if sys.stdin.buffer.read(1) != b"G":
        return 2
    if args[0] == "selftest-exit":
        return 0
    if args[0] == "selftest-tree":
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(100)"])
        Path(args[1]).write_text(str(p.pid))
        time.sleep(100)
        return 1
    script = (ROOT / args[0]).resolve()
    if not script.is_relative_to(ROOT):
        raise ValueError(script)
    if script in (ROOT / "exp78/run_pilot.ps1", ROOT / "exp82/run_pilot.ps1"):
        return subprocess.call(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                                "-File", str(script), *args[1:]], cwd=ROOT)
    sys.argv = [str(script), *args[1:]]
    sys.path[0] = str(script.parent)
    runpy.run_path(str(script), run_name="__main__")
    return 0

def selftest():
    import psutil
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        folder = Path(td)
        ok = supervise("ok", ["selftest-exit"], 10, folder, .25)
        pid_file = folder / "child.pid"
        timed = supervise("timeout", ["selftest-tree", str(pid_file)], 3, folder, .25)
        pid = int(pid_file.read_text())
        for _ in range(20):
            if not psutil.pid_exists(pid):
                break
            time.sleep(.1)
        assert ok["status"] == "finished" and timed["status"] == "timed_out"
        assert ok["wake_release_confirmed"] and timed["wake_release_confirmed"] and not psutil.pid_exists(pid)
        print("verified successful exit, deadline, descendant termination and wake release")
        save(HERE / "autocierre_prueba.json", dict(verified_utc=stamp().isoformat(),
             normal_exit=ok["exit_code"], timeout_exit=timed["exit_code"], descendant_alive=False,
             wake_release_confirmed=True))

if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        sys.exit(child(sys.argv[2:]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=[*JOBS, "selftest"])
    args = parser.parse_args()
    if args.job == "selftest":
        selftest()
    else:
        minutes, command = JOBS[args.job]
        end = supervise(args.job, command, minutes * 60, HERE)
        sys.exit(0 if end["status"] == "finished" else 1)

