"""Cloud reference chain on the PC (01/12/2026, user: « Can you give everything you do to the PC? »; replaces the Mac's
cloud_now.sh and cloud_after_local.sh). Same steps and rules:
  A+B. Astra 6.2 and Mistral Large 4 (user's request 01/12 ~12:00), one independent queue each: QCM, HealthBench,
     AgentClinic (once the local models' AgentClinic is over: the laptop's patient model is shared);
  C. once the 6 local models are completely finished (ALL_DONE.txt) AND after the weekly Claude quota reset
     (03/12 01:00 UTC = 02:00 Paris, epoch 1796259600; user: « Après la remise à zéro »): the whole cloud queue, Fable
     5.2 included (every step skips what is done);
  D. MedHELM for the cloud models only if the weekly utilization is < 0.80 (user: « Oui, si le quota le permet »),
     through cloud_openai_proxy.py on 127.0.0.1:11501;
  E. qcm_rescore + qcm_letter_map (Opus mapping of letterless answers, user's OK) + healthbench report, then Opus writes
     cloud-reference.md. Flag CLOUD_CHAIN_DONE.txt.
quota_guard.py runs throughout (CLOUD_PAUSE at >= 90 % of the weekly all-models limit). Resumable: rerun to continue.
Log: cloud_queue.log. Run with the venv python: python -u cloud_chain_pc.py"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
HOME = os.path.expanduser("~")
RESET = 1796259600
ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
       "CLAUDE_BIN": os.environ.get("CLAUDE_BIN") or os.path.join(HOME, ".local", "bin", "claude.exe"),
       "CLOUD_PROXY": "http://127.0.0.1:11501/v1", "PROXY_HOST": "127.0.0.1"}
LOG = os.path.join(HERE, "cloud_queue.log")


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def run(args, extra=None):
    log("CHAIN RUN " + " ".join(args))
    with open(LOG, "a", encoding="utf-8") as f:
        return subprocess.run([PY, "-u"] + args, cwd=HERE, env={**ENV, **(extra or {})}, stdout=f,
                              stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode


def has(p):
    return os.path.exists(os.path.join(HERE, p))


def utilization():
    out = subprocess.run([PY, "quota_guard.py", "--once"], cwd=HERE, env=ENV, capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stdout
    try:
        return float(out.strip().strip("()").split(",")[0])
    except ValueError:
        return 1.0


def running_queues():
    """cloud_queue.py processes already running (Astra / Mistral launched on their own, 01/12 23:40)."""
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'cloud_queue\\.py' -and "
                          "$_.Name -eq 'python.exe' }).Count"], capture_output=True, text=True).stdout.strip()
    try:
        return int(out or 0)
    except ValueError:
        return 0


def main():
    log("CHAIN (PC) start")
    guard = subprocess.Popen([PY, "-u", "quota_guard.py"], cwd=HERE, env=ENV, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    # A+B (01/12 23:30): one independent queue per model (a blocked Astra no longer holds Mistral back); AgentClinic
    # waits inside for the local models' AgentClinic to be over (the laptop's patient model is shared)
    while not has(os.path.join("agentclinic", "Mistral-Small-3.2-applayer.fidelity.json")):
        time.sleep(600)
    procs = []
    for m in [] if os.environ.get("CHAIN_SKIP_AB") else ("Mistral-Large-4", "Astra-6.2"):
        log(f"CHAIN RUN cloud_queue.py {m} (all lanes)")
        procs.append(subprocess.Popen([PY, "-u", "cloud_queue.py", m], cwd=HERE, env=ENV, stdin=subprocess.DEVNULL,
                                      stdout=open(LOG, "a", encoding="utf-8"), stderr=subprocess.STDOUT))
    for p in procs:
        p.wait()
    log(f"CHAIN waiting for ALL_DONE.txt and the quota reset ({time.ctime(RESET + 300)})")
    while time.time() < RESET + 300 or not has("ALL_DONE.txt") or running_queues():
        time.sleep(600)
    run(["cloud_queue.py"])                                                                          # C (all 3)
    u = utilization()
    if u < 0.80:                                                                                     # D
        log(f"MEDHELM cloud: weekly utilization {u:.2f} < 0.80, running it")
        open(os.path.join(HERE, "CLOUD_MEDHELM_RUNNING"), "w").close()
        proxy = subprocess.Popen([PY, "-u", "cloud_openai_proxy.py"], cwd=HERE, env=ENV, stdin=subprocess.DEVNULL,
                                 stdout=open(os.path.join(HERE, "cloud_proxy.log"), "a"), stderr=subprocess.STDOUT)
        time.sleep(5)
        run(["medhelm_cloud.py"])
        proxy.terminate()
        os.remove(os.path.join(HERE, "CLOUD_MEDHELM_RUNNING"))
    else:
        log(f"MEDHELM cloud SKIPPED: weekly utilization {u:.2f} >= 0.80")
    run(["qcm_rescore.py", os.path.join(HERE, "qcm")])                                               # E
    run(["qcm_letter_map.py", os.path.join(HERE, "qcm")])
    run(["healthbench_mlx.py", "report"])
    log("WRITEUP cloud-reference.md (Opus)")
    with open(os.path.join(HERE, "cloud_report_prompt.txt"), encoding="utf-8") as pr, open(LOG, "a", encoding="utf-8") as f:
        subprocess.run([ENV["CLAUDE_BIN"], "-p", "--model", "claude-opus-5-5", "--effort", "medium", "--allowedTools",
                        "Read,Write,Glob,Grep", "--no-session-persistence", "--strict-mcp-config"],
                       stdin=pr, stdout=f, stderr=subprocess.STDOUT, cwd=HERE, env=ENV, timeout=3600)
    guard.terminate()
    log("CLOUD CHAIN END")
    open(os.path.join(HERE, "CLOUD_CHAIN_DONE.txt"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
