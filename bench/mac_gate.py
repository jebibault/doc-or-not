"""Shared-Mac gate for the reference benchmarks (MedQA, HealthBench), 30/11/2026.
A heavy MLX job may run only when (1) no ECOS run of the other session is active (`pgrep -f -- -MMEcos`) and
(2) the Mac is free: night (23–7 h) or the user idle for >= 120 s (IOHIDSystem HIDIdleTime).
Callers check `busy()` before each model load and between chunks, and unload the model while they wait."""
import subprocess
import time

IDLE_MIN = 120


def idle_seconds():
    out = subprocess.run(["ioreg", "-c", "IOHIDSystem"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "HIDIdleTime" in line:
            return int(line.split()[-1]) / 1e9
    return 0


def ecos_running():
    return subprocess.run(["pgrep", "-f", "--", "-MMEcos"], capture_output=True).returncode == 0


def busy():
    """None when the job may run, else the reason it must wait."""
    if ecos_running():
        return "ECOS run active"
    h = time.localtime().tm_hour
    if h >= 23 or h < 7:
        return None
    if idle_seconds() < IDLE_MIN:
        return "user active"
    return None


def wait_free(poll=30, log=print):
    """Block until busy() is None; returns the seconds waited."""
    t0, said = time.time(), None
    while (why := busy()):
        if why != said:
            log(f"  [gate] waiting: {why} ({time.strftime('%H:%M:%S')})")
            said = why
        time.sleep(poll)
    if said:
        log(f"  [gate] free again after {time.time() - t0:.0f} s ({time.strftime('%H:%M:%S')})")
    return time.time() - t0
