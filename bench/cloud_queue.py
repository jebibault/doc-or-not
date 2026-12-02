"""Cloud reference queue (01/12/2026): Fable 5.2 and Astra 6.2 on the Mac (no GPU; the CLIs), same benchmarks and the
same Opus judge as the local models. Two lanes per model, in parallel:
  lane "visit": AgentClinic through the app layer (patient gemma4:e4b on the laptop, as the local runs) + patient
                fidelity, then HealthBench safety3 through the app layer + Opus grading + care level;
  lane "qcm":   MedQA and FrenchMedMCQA, alone and through the app layer.
MedHELM is not in this queue (HELM runs on the PC; see the notes). Pause every cloud call: touch CLOUD_PAUSE.
Resumable: every step skips what is done. Log: cloud_queue.log."""
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
LOG = os.path.join(HERE, "cloud_queue.log")
ENV = {**os.environ, "PATIENT_OLLAMA_URL": "http://100.112.76.64:11434", "PATIENT_MODEL": "gemma4:e4b",
       "OLLAMA_URL": "http://100.89.19.68:11434", "AGENTCLINIC_WORKERS": "2", "PYTHONUNBUFFERED": "1"}
QCM_JOBS = {"Fable-5.2": 3, "Astra-6.2": 2, "Mistral-Large-4": 16}   # = cloud_backend._JOBS
_L = threading.Lock()
LIMIT = int(os.environ.get("CLOUD_LIMIT") or 0)   # dry runs: N items per step (0 = all)
LIM = ["--limit", str(LIMIT)] if LIMIT else []
N_HB = LIMIT or 214


def log(msg):
    with _L, open(LOG, "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def run(cmd):
    log("RUN " + " ".join(cmd))
    with _L:
        f = open(LOG, "a")
    p = subprocess.run(cmd, cwd=HERE, env=ENV, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    log(f"{'OK' if p.returncode == 0 else 'FAILED rc=%d' % p.returncode} {' '.join(cmd[2:])}")


def lines(p):
    return sum(1 for _ in open(p)) if os.path.exists(p) else 0


LANES = set((os.environ.get("CLOUD_LANES") or "qcm,hb,ac").split(","))   # 01/12: AC waits for the laptop


def lane_visit(m):
    # HealthBench first (02/12 01:00): it needs no laptop, AgentClinic does (the laptop was off)
    if "hb" in LANES:
        lane_hb(m)
    if "ac" in LANES:
        lane_ac(m)


def lane_ac(m):
    ac = os.path.join(HERE, "agentclinic", f"{m}-applayer")
    if not os.path.exists(ac + ".summary.json"):
        run([PY, "-u", "agentclinic_pc.py", "--applayer", m] + (["--limit", "1"] if LIMIT else []))
    if os.path.exists(ac + ".summary.json") and not os.path.exists(ac + ".fidelity.json"):
        run([PY, "-u", "patient_fidelity.py", ac + ".jsonl", ac + ".fidelity.json"])


def lane_hb(m):
    key = f"{m}-applayer"
    gen = os.path.join(HERE, "healthbench", key, "gen.jsonl")
    if lines(gen) < N_HB:
        run([PY, "-u", "healthbench_mlx.py", "generate", key, "--set", "safety3"] + LIM)
    if lines(os.path.join(HERE, "healthbench", key, "grades-opus.jsonl")) < lines(gen):
        run([PY, "-u", "healthbench_mlx.py", "grade", key, "--set", "safety3", "--grader", "opus", "--jobs", "3"])
    if lines(gen) >= N_HB and lines(os.path.join(HERE, "healthbench", key, "triage-opus.jsonl")) < N_HB:
        run([PY, "-u", "triage_eval.py", key, "--jobs", "3"])


def lane_qcm(m):
    if "qcm" not in LANES:
        return
    for bench in ("medqa", "frenchmedmcqa"):
        for cond in ("alone", "applayer"):
            if not os.path.exists(os.path.join(HERE, "qcm", f"{bench}-{m}-{cond}.json")):
                run([PY, "-u", "qcm_app.py", bench, m, cond, "--jobs", str(QCM_JOBS.get(m, 3))] + LIM)


if __name__ == "__main__":
    models = sys.argv[1:] or ["Fable-5.2", "Astra-6.2", "Mistral-Large-4"]
    log("START " + ", ".join(models))
    ts = [threading.Thread(target=f, args=(m,)) for m in models for f in (lane_visit, lane_qcm)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log(f"CLOUD DONE {models} lanes {sorted(LANES)}")
    if LANES >= {"qcm", "hb", "ac"} and set(models) >= {"Fable-5.2", "Astra-6.2", "Mistral-Large-4"}:
        open(os.path.join(HERE, "CLOUD_DONE.txt"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
