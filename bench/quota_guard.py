"""Quota guard for the cloud reference runs (01/12/2026, user's decision): every 10 min a tiny Haiku call reads the
weekly all-models utilization from the CLI's rate_limit_event; >= 0.90 creates CLOUD_PAUSE (every cloud call waits),
< 0.85 removes it again (only if this guard created it). Usage: python3 quota_guard.py [--once]
Writes quota_guard.log; prints the utilization with --once."""
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PAUSE = os.path.join(HERE, "CLOUD_PAUSE")
LOG = os.path.join(HERE, "quota_guard.log")
HIGH, LOW = 0.90, 0.85


def utilization():
    p = subprocess.run([os.environ.get("CLAUDE_BIN", "claude"), "-p", "--model", "claude-haiku-5-5", "--tools", "", "--no-session-persistence",
                        "--strict-mcp-config", "--setting-sources", "", "--output-format", "stream-json", "--verbose"],
                       input="Reply with: ok", capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=300, cwd=tempfile.gettempdir())
    for line in p.stdout.splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("type") == "rate_limit_event":
            w = e["rate_limit_info"].get("unifiedWindows", {}).get("seven_day")
            if w:
                return w["utilization"], w["resetsAt"]
    return None, None


def log(msg):
    with open(LOG, "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


if __name__ == "__main__":
    if "--once" in sys.argv:
        print(utilization())
        sys.exit()
    mine = False
    while not os.path.exists(os.path.join(HERE, "CLOUD_DONE.txt")) or os.path.exists(os.path.join(HERE, "CLOUD_MEDHELM_RUNNING")):
        try:
            u, reset = utilization()
        except Exception as e:   # noqa: BLE001
            u, reset = None, None
            log(f"read failed: {e}")
        if u is not None:
            if u >= HIGH and not os.path.exists(PAUSE):
                open(PAUSE, "w").write(f"quota_guard: weekly all-models {u:.2f}\n")
                mine = True
                log(f"PAUSE: weekly all-models utilization {u:.2f} >= {HIGH}")
            elif u < LOW and mine and os.path.exists(PAUSE):
                os.remove(PAUSE)
                mine = False
                log(f"RESUME: utilization {u:.2f}")
            else:
                log(f"utilization {u:.2f}{' (paused)' if os.path.exists(PAUSE) else ''}")
        time.sleep(600)
