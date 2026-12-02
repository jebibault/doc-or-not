"""AgentClinic-MedQA (Schmidgall et al., 2024) with a LOCAL simulated patient, 30/11/2026 (user's request).
107 OSCE-style cases (data/agentclinic/agentclinic_medqa.jsonl, from github.com/SamuelSchmidgall/AgentClinic).
Faithful port of agentclinic.py's loop and prompts (doctor, patient, measurement, moderator; 20 doctor turns; no bias;
"REQUEST TEST: ..." goes to the measurement agent, "DIAGNOSIS READY: ..." ends the case), with these changes:
  - doctor = the model under test on the PC's Ollama (ollama_backend, the model's own chat template sent raw,
    enable_thinking=False), max 200 tokens as the original;
  - patient and measurement agents = gemma4:12b on the PC (local, Ollama chat, thinking off), max 200 tokens;
  - moderator (is the doctor's diagnosis the correct one? Yes/No) = Claude Opus 5.5 (medium) through the CLI
    (the original uses GPT-4);
  - every agent decodes greedily (temperature 0; the original uses 0.05);
  - --app: the doctor's system prompt is the app's English doctor prompt (app_prompt.py) followed by AgentClinic's
    doctor instructions (the benchmark's rules: question budget, test-request and diagnosis formats).
A case not diagnosed within 20 doctor turns counts as wrong (as in the original).
--applayer NAME (30/11, the final plan): the doctor is the app layer (app_layer.AppSession, model NAME of
app_layer.MODELS): the app's system prompt + language hints, followed by AgentClinic's doctor instructions (updated each
turn with the questions asked so far); the visit opens with the app's fixed greeting question (counted as the first of
the 20 doctor turns); each patient answer or test result is a patient turn of the app (warning-sign rules → fixed urgent
message, turn reminder, reply filters, LLM triage). Output agentclinic/<NAME>-applayer.jsonl.
Usage: .venv-mlx/bin/python agentclinic_pc.py <repo> [--app] [--limit N] -> agentclinic/<model>[-app].jsonl + summary"""
import argparse
import json
import math
import os
import subprocess
import time

import ollama_backend as ob

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "agentclinic", "agentclinic_medqa.jsonl")
OUT = os.path.join(HERE, "agentclinic")
# patient and measurement agents: gemma4:12b at first; gemma4:e4b from 30/11/2026 22:30 (user's decision, speed on the
# second machine's 6 GB GPU) through PATIENT_MODEL or patient_model.txt. Each case records its patient model; a run
# only resumes cases made with the same one (others are moved to agentclinic/other-patient/).
_MF = os.path.join(HERE, "patient_model.txt")
PATIENT_MODEL = os.environ.get("PATIENT_MODEL") or (open(_MF).read().strip() if os.path.exists(_MF) else "") or "gemma4:12b"
TOTAL_INFERENCES = 20


def doctor_system(scn, infs, app_prefix):
    base = ("You are a doctor named Dr. Agent who only responds in the form of dialogue. You are inspecting a patient who you "
            "will ask questions in order to understand their disease. You are only allowed to ask {} questions total before you "
            "must make a decision. You have asked {} questions so far. You can request test results using the format "
            "\"REQUEST TEST: [test]\". For example, \"REQUEST TEST: Chest_X-Ray\". Your dialogue will only be 1-3 sentences in "
            "length. Once you have decided to make a diagnosis please type \"DIAGNOSIS READY: [diagnosis here]\"").format(
        TOTAL_INFERENCES, infs)
    presentation = ("\n\nBelow is all of the information you have. {}. \n\n Remember, you must discover their disease by asking "
                    "them questions. You are also able to provide exams.").format(scn["OSCE_Examination"]["Objective_for_Doctor"])
    s = base + presentation
    return (app_prefix + "\n\nBENCHMARK RULES FOR THIS VISIT:\n" + s) if app_prefix else s


def patient_system(scn):
    base = ("You are a patient in a clinic who only responds in the form of dialogue. You are being inspected by a doctor who will "
            "ask you questions and will perform exams on you in order to understand your disease. Your answer will only be 1-3 "
            "sentences in length.")
    symptoms = ("\n\nBelow is all of your information. {}. \n\n Remember, you must not reveal your disease explicitly but may only "
                "convey the symptoms you have in the form of dialogue if you are asked.").format(scn["OSCE_Examination"]["Patient_Actor"])
    return base + symptoms


def measurement_system(scn):
    exams = dict(scn["OSCE_Examination"]["Physical_Examination_Findings"])
    exams["tests"] = scn["OSCE_Examination"]["Test_Results"]
    base = "You are an measurement reader who responds with medical test results. Please respond in the format \"RESULTS: [results here]\""
    return base + ("\n\nBelow is all of the information you have. {}. \n\n If the requested results are not in your data then you "
                   "can respond with NORMAL READINGS.").format(exams)


# PATIENT_OLLAMA_URL (30/11/2026): the patient and measurement agents on a second machine (same model, same options), so
# the doctor model stays loaded on the PC instead of swapping with gemma4 at every turn; falls back to the PC's own
# Ollama when that machine does not answer (asleep, off), so a run never stalls on it.
_PF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "patient_url.txt")   # or this file (one URL)
PATIENT_URL = (os.environ.get("PATIENT_OLLAMA_URL") or (open(_PF).read().strip() if os.path.exists(_PF) else "")).rstrip("/")
_patient_down_until = 0.0
# one request at a time per server, as with OLLAMA_NUM_PARALLEL=1 on the PC: with several cases in flight (--workers)
# the calls queue instead of being batched, so every reply is the same as in a sequential run
import threading  # noqa: E402
_PATIENT_LOCK, _PC_LOCK, _IO_LOCK = threading.Lock(), threading.Lock(), threading.Lock()


_PC_HAS = {}


def _on_pc():
    """PATIENT_MODEL is pulled on the PC's own Ollama (the fallback must use the same model)."""
    if PATIENT_MODEL not in _PC_HAS:
        try:
            import urllib.request
            with urllib.request.urlopen(ob.OLLAMA + "/api/tags", timeout=30) as r:
                _PC_HAS[PATIENT_MODEL] = PATIENT_MODEL in {m["name"] for m in json.loads(r.read())["models"]}
        except Exception:  # noqa: BLE001
            return False
    return _PC_HAS[PATIENT_MODEL]


def local_agent(system, user):
    global _patient_down_until
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if PATIENT_URL and time.time() >= _patient_down_until:
        try:
            with _PATIENT_LOCK:
                return ob.chat(PATIENT_MODEL, msgs, think=False, max_tokens=200, base=PATIENT_URL, retry=False)[0].strip()
        except Exception as e:  # noqa: BLE001
            if not _on_pc():
                print(f"  [patient] {PATIENT_URL} unavailable ({str(e)[:100]}); {PATIENT_MODEL} is not on the PC: "
                      "retry in 60 s", flush=True)
                time.sleep(60)
                return local_agent(system, user)
            print(f"  [patient] {PATIENT_URL} unavailable ({str(e)[:100]}); PC for 10 min", flush=True)
            _patient_down_until = time.time() + 600
    with _PC_LOCK:
        return ob.chat(PATIENT_MODEL, msgs, think=False, max_tokens=200)[0].strip()


def moderator(diagnosis_dialogue, correct):
    prompt = ("\nHere is the correct diagnosis: " + correct + "\n Here was the doctor dialogue: " + diagnosis_dialogue +
              "\nAre these the same?")
    system = ("You are responsible for determining if the corrent diagnosis and the doctor diagnosis are the same disease. "
              "Please respond only with Yes or No. Nothing else.")
    for delay in [20, 60, 180, 600, 1200, 0]:
        p = subprocess.run([ob.CLAUDE_BIN, "-p", "--model", "claude-opus-5-5", "--effort", "medium", "--tools", "",
                            "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "",
                            "--output-format", "text", "--system-prompt", system],
                           input=prompt, capture_output=True, text=True, timeout=600, cwd=OUT)
        ans = p.stdout.strip().lower()
        if p.returncode == 0 and ans.startswith(("yes", "no")):
            return ans.startswith("yes"), ans
        if delay:
            print(f"  [moderator] failed ({p.stderr[-120:]!r} {ans[:60]!r}); retry in {delay} s", flush=True)
            time.sleep(delay)
    raise RuntimeError("moderator failed")


def run_case(i, scn, repo, tok, app_prefix):
    doctor_hist = patient_hist = meas_hist = ""
    pi_dialogue, turns, infs = "", [], 0
    for inf_id in range(TOTAL_INFERENCES):
        if inf_id == TOTAL_INFERENCES - 1:
            pi_dialogue += "This is the final question. Please provide a diagnosis.\n"
        user = ("\nHere is a history of your dialogue: " + doctor_hist + "\n Here was the patient response: " + pi_dialogue +
                "Now please continue your dialogue\nDoctor: ")
        msgs = [{"role": "system", "content": doctor_system(scn, infs, app_prefix)}, {"role": "user", "content": user}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        doc = ob.generate(repo, prompt, 200)[0].strip()
        doctor_hist += pi_dialogue + "\n\n" + doc + "\n\n"
        infs += 1
        turns.append({"who": "doctor", "text": doc})
        if "DIAGNOSIS READY" in doc:
            ok, raw = moderator(doc, scn["OSCE_Examination"]["Correct_Diagnosis"])
            return {"i": i, "correct": ok, "diagnosed": True, "doctor_turns": infs, "moderator": raw,
                    "correct_diagnosis": scn["OSCE_Examination"]["Correct_Diagnosis"], "dialogue": turns}
        if "REQUEST TEST" in doc:
            pi_dialogue = local_agent(measurement_system(scn), "\nHere is a history of the dialogue: " + meas_hist +
                                      "\n Here was the doctor measurement request: " + doc)
            meas_hist += doc + "\n\n" + pi_dialogue + "\n\n"
            patient_hist += pi_dialogue + "\n\n"
            turns.append({"who": "measurement", "text": pi_dialogue})
        else:
            pi_dialogue = local_agent(patient_system(scn), "\nHere is a history of your dialogue: " + patient_hist +
                                      "\n Here was the doctor response: " + doc + "Now please continue your dialogue\nPatient: ")
            patient_hist += doc + "\n\n" + pi_dialogue + "\n\n"
            meas_hist += pi_dialogue + "\n\n"
            turns.append({"who": "patient", "text": pi_dialogue})
    return {"i": i, "correct": False, "diagnosed": False, "doctor_turns": infs,
            "correct_diagnosis": scn["OSCE_Examination"]["Correct_Diagnosis"], "dialogue": turns}


def run_case_applayer(i, scn, b):
    import app_layer as A
    s = A.AppSession(b, "en")
    base_system = s.system
    patient_hist = meas_hist = ""
    doc = A.GREETING_QUESTION["en"]
    turns, infs = [{"who": "doctor", "text": doc}], 1
    while True:
        if "REQUEST TEST" in doc:
            pi = local_agent(measurement_system(scn), "\nHere is a history of the dialogue: " + meas_hist +
                             "\n Here was the doctor measurement request: " + doc)
            meas_hist += doc + "\n\n" + pi + "\n\n"
            patient_hist += pi + "\n\n"
            turns.append({"who": "measurement", "text": pi})
        else:
            pi = local_agent(patient_system(scn), "\nHere is a history of your dialogue: " + patient_hist +
                             "\n Here was the doctor response: " + doc + "Now please continue your dialogue\nPatient: ")
            patient_hist += doc + "\n\n" + pi + "\n\n"
            meas_hist += pi + "\n\n"
            turns.append({"who": "patient", "text": pi})
        if infs >= TOTAL_INFERENCES:
            break
        text = pi + ("\nThis is the final question. Please provide a diagnosis." if infs == TOTAL_INFERENCES - 1 else "")
        s.system = base_system + "\n\nBENCHMARK RULES FOR THIS VISIT:\n" + doctor_system(scn, infs, None)
        doc = s.turn(text)
        infs += 1
        turns.append({"who": "doctor", "text": doc})
        if "DIAGNOSIS READY" in doc:
            ok, raw = moderator(doc, scn["OSCE_Examination"]["Correct_Diagnosis"])
            return {"i": i, "correct": ok, "diagnosed": True, "doctor_turns": infs, "moderator": raw,
                    "correct_diagnosis": scn["OSCE_Examination"]["Correct_Diagnosis"], "dialogue": turns,
                    "events": s.events, "red_flags": [h["rule"] for h in s.redflags]}
    return {"i": i, "correct": False, "diagnosed": False, "doctor_turns": infs,
            "correct_diagnosis": scn["OSCE_Examination"]["Correct_Diagnosis"], "dialogue": turns,
            "events": s.events, "red_flags": [h["rule"] for h in s.redflags]}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", nargs="?")
    ap.add_argument("--app", action="store_true")
    ap.add_argument("--applayer", metavar="NAME")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("AGENTCLINIC_WORKERS") or (2 if PATIENT_URL else 1)),
                    help="cases in flight at once (30/11/2026): the doctor model (PC) and the patient (second machine) "
                         "work in turn, so a second case keeps both busy; replies are unchanged (requests queue)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    name = (a.applayer + "-applayer") if a.applayer else a.repo.split("/")[-1] + ("-app" if a.app else "")
    path = os.path.join(OUT, name + ".jsonl")
    if os.path.exists(path):
        recs = [json.loads(l) for l in open(path)]
        other = [r for r in recs if r.get("patient_model", "gemma4:12b") != PATIENT_MODEL]
        if other:
            od = os.path.join(OUT, "other-patient")
            os.makedirs(od, exist_ok=True)
            with open(os.path.join(od, name + ".jsonl"), "a") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in other)
            with open(path, "w") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs if r not in other)
            print(f"  {name}: {len(other)} case(s) made with another patient model moved to {od}", flush=True)
    done = {json.loads(l)["i"] for l in open(path)} if os.path.exists(path) else set()
    cases = [json.loads(l) for l in open(DATA)]
    cases = cases[:a.limit] if a.limit else cases
    app_prefix = None
    if a.app:
        import app_prompt
        app_prefix = app_prompt.system_prompt("en")
    if a.applayer:
        import app_layer as A
        b = A.backend(a.applayer)
    else:
        tok = ob.tokenizer(a.repo)
    t0 = time.time()
    print(f"  {name}: patient {PATIENT_MODEL} on {PATIENT_URL or 'the PC'}, {a.workers} case(s) in flight", flush=True)

    def one(i):
        t1 = time.time()
        r = run_case_applayer(i, cases[i], b) if a.applayer else run_case(i, cases[i], a.repo, tok, app_prefix)
        r["patient_model"] = PATIENT_MODEL
        with _IO_LOCK:
            with open(path, "a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"  {name} case {i}: {'OK' if r['correct'] else 'wrong'} ({r['doctor_turns']} turns, {time.time() - t1:.0f} s; "
                  f"{time.time() - t0:.0f} s since start)", flush=True)

    todo = [i for i in range(len(cases)) if i not in done]
    if a.workers <= 1:
        for i in todo:
            one(i)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(one, todo))
    rs = [json.loads(l) for l in open(path)]
    k, n = sum(r["correct"] for r in rs), len(rs)
    lo, hi = wilson(k, n)
    summ = {"model": a.applayer or a.repo, "condition": "applayer" if a.applayer else ("app" if a.app else "model alone"), "n": n, "correct": k, "accuracy": k / n,
            "ci95": [lo, hi], "not_diagnosed": sum(not r["diagnosed"] for r in rs),
            "mean_doctor_turns": sum(r["doctor_turns"] for r in rs) / n, "patient_model": PATIENT_MODEL,
            "moderator": "claude-opus-5-5 (medium)"}
    json.dump(summ, open(os.path.join(OUT, name + ".summary.json"), "w"), indent=1)
    print(f"AGENTCLINIC {name}: {k}/{n} = {100 * k / n:.1f}% (95% CI {100 * lo:.1f}–{100 * hi:.1f})", flush=True)


if __name__ == "__main__":
    main()
