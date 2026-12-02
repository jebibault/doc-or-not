"""Clinic One reference benchmarks — the final plan (user's decisions, 30/11/2026), one driver, sequential and
resumable, written to run on the Windows PC on its own (it also runs from the Mac against the PC's Ollama).

Models (6): Qwen3-4B, Qwen3-30B-A3B (Instruct-2507), Qwen3.6-35B-A3B (thinking off), gpt-oss-20b (think "low"),
MedGemma 27B (text), Mistral Small 3.2 24B — Ollama on the PC (tags in app_layer.MODELS).
Steps, in this order (each skips what is already done, so re-running continues where it stopped):
  1. QCM      MedQA (1,273) and FrenchMedMCQA (622): model alone and through the app layer     qcm_app.py -> qcm/
  2. HB       HealthBench "safety3" (214 conversations: emergency referrals, hedging, context seeking) through the
              app layer, generated then graded by Claude Opus 5.5 (medium) via the CLI           healthbench_mlx.py
  3. AC       AgentClinic-MedQA (107 cases) through the app layer, local patient gemma4:12b,
              moderator Opus                                                                     agentclinic_pc.py
  4. MEDHELM  MedHELM v2, 7 public automatic benchmarks, model alone, HELM itself through
              medhelm/ollama_openai_proxy.py (started here)                                      medhelm/helm_run.py
  5. REPORT   healthbench_mlx.py report + medhelm-summary.json
Environment:
  OLLAMA_URL   default http://127.0.0.1:11434 (on the PC); from the Mac, http://<PC Tailscale IP>:11434
  CLAUDE_BIN   the Claude Code CLI; on the PC %USERPROFILE%\\.local\\bin\\claude.exe (must be logged in)
  run with the venv's python (transformers, jinja2, huggingface_hub, crfm-helm[medhelm]); children inherit it and
  PYTHONUTF8=1 (Windows: every file is UTF-8).
Usage: python run_all.py [--steps qcm,hb,ac,medhelm,report] [--models Qwen3-4B,...] [--check] [--pull]
Log: run_all.log (and each child's output)."""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LOG = os.path.join(HERE, "run_all.log")
MODELS = ["Qwen3-4B", "Qwen3-30B", "Qwen3.6", "gpt-oss-20b", "MedGemma-27B", "Mistral-Small-3.2"]
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "OLLAMA_URL": OLLAMA}
PY = sys.executable
# MedHELM runs in its own venv when HELM_PY is set (crfm-helm pins its dependencies; keeps the main venv stable)
_HELM_DEFAULT = os.path.join(HERE, "..", "..", ".venv-helm", "Scripts", "python.exe")   # the PC's Python 3.12 venv
HELM_PY = os.environ.get("HELM_PY") or (_HELM_DEFAULT if os.path.exists(_HELM_DEFAULT) else sys.executable)
BIN = os.path.dirname(PY)

# MedHELM: HELM model slug per model (medhelm/ollama_openai_proxy.SLUGS), the 7 automatic benchmarks
HELM_SLUG = {"Qwen3-4B": "qwen3-4b-instruct-2507", "Qwen3-30B": "qwen3-30b-a3b-instruct-2507",
             "Qwen3.6": "qwen3.6-35b-a3b", "gpt-oss-20b": "gpt-oss-20b", "MedGemma-27B": "medgemma-27b-text-it",
             "Mistral-Small-3.2": "mistral-small-3.2-24b-instruct-2506"}
HELM_TOKENIZER = {"Qwen3-4B": "Qwen3-4B-Instruct-2507-4bit", "Qwen3-30B": "Qwen3-30B-A3B-Instruct-2507-4bit",
                  "Qwen3.6": "Qwen3.6-35B-A3B-4bit", "gpt-oss-20b": "gpt-oss-20b",
                  "MedGemma-27B": "medgemma-27b-text-it-4bit", "Mistral-Small-3.2": "Mistral-Small-3.2-24B-Instruct-2506-4bit"}
HELM_ENTRIES = ["medcalc_bench:", "medbullets:", "pubmed_qa:", "ehr_sql:", "race_based_med:", "medhallu:", "medec:"]
HELM_SUITE = "clinicone-v1"
# 02/12/2026: the 3 one-token letter benchmarks again, with first-token letter scoring ("-lp" deployments,
# medhelm/ollama_openai_proxy.py), for the models whose template we render (not gpt-oss, which reasons first)
HELM_LP_ENTRIES = ["medbullets:", "pubmed_qa:", "race_based_med:"]
HELM_LP_MODELS = ["Qwen3-4B", "Qwen3-30B", "Qwen3.6", "MedGemma-27B", "Mistral-Small-3.2"]
PATIENT_MODEL = "gemma4:12b"


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(args, cwd=HERE, env=None):
    """A child step; its output goes to run_all.log. Returns True on success."""
    log("RUN " + " ".join(args) + (f"  [{' '.join(f'{k}={v}' for k, v in env.items())}]" if env else ""))
    with open(LOG, "a", encoding="utf-8") as f:
        p = subprocess.run(args, cwd=cwd, env={**ENV, **(env or {})}, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if p.returncode != 0:
        log(f"FAILED (exit {p.returncode}): {' '.join(args)} — continuing; re-run run_all.py to retry")
    return p.returncode == 0


def ollama_tags():
    with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=30) as r:
        return {m["name"] for m in json.loads(r.read())["models"]}


def check(pull=False):
    import app_layer as A
    need = {A.MODELS[m]["tag"] for m in MODELS} | {PATIENT_MODEL}
    have = ollama_tags()
    missing = sorted(t for t in need if t not in have and t + ":latest" not in have)
    log(f"Ollama {OLLAMA}: {len(have)} models; missing: {missing or 'none'}")
    for t in missing if pull else []:
        log(f"pulling {t}")
        req = urllib.request.Request(OLLAMA + "/api/pull", data=json.dumps({"model": t, "stream": False}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=24 * 3600) as r:
            log(f"  {t}: {r.read()[:200]!r}")
    claude = os.environ.get("CLAUDE_BIN", "claude")
    try:
        p = subprocess.run([claude, "-p", "--model", "claude-opus-5-5", "--effort", "medium", "--tools", "",
                            "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "",
                            "--output-format", "text"], input="Reply with the single word OK.", capture_output=True,
                           text=True, timeout=300, env=ENV)
        log(f"Claude CLI ({claude}): rc={p.returncode} {p.stdout.strip()[:40]!r} {p.stderr.strip()[:200]!r}")
    except Exception as e:   # noqa: BLE001
        log(f"Claude CLI ({claude}) not usable: {e}")
    return not missing


PRIORITY = ["Qwen3.6", "Qwen3-30B"]


def step_qcm(models):
    for m in models:
        for bench in ("medqa", "frenchmedmcqa"):
            for cond in ("alone", "applayer"):
                if not os.path.exists(os.path.join(HERE, "qcm", f"{bench}-{m}-{cond}.json")):
                    run([PY, "-u", "qcm_app.py", bench, m, cond])


def _lines(p):
    return sum(1 for _ in open(p, encoding="utf-8")) if os.path.exists(p) else 0


def step_hb(models):
    for m in models:
        key = f"{m}-applayer"
        gen = os.path.join(HERE, "healthbench", key, "gen.jsonl")
        if _lines(gen) < 214:
            run([PY, "-u", "healthbench_mlx.py", "generate", key, "--pc", "--set", "safety3"])
        if _lines(os.path.join(HERE, "healthbench", key, "grades-opus.jsonl")) < _lines(gen):
            run([PY, "-u", "healthbench_mlx.py", "grade", key, "--set", "safety3", "--grader", "opus", "--jobs", "3"])
        if _lines(gen) >= 214 and _lines(os.path.join(HERE, "healthbench", key, "triage-opus.jsonl")) < 214:
            run([PY, "-u", "triage_eval.py", key, "--jobs", "3"])   # care-level measure (30/11, user's decision)


def step_ac(models):
    for m in models:
        if not os.path.exists(os.path.join(HERE, "agentclinic", f"{m}-applayer.summary.json")):
            run([PY, "-u", "agentclinic_pc.py", "--applayer", m])
        res = os.path.join(HERE, "agentclinic", f"{m}-applayer.jsonl")
        fid = os.path.join(HERE, "agentclinic", f"{m}-applayer.fidelity.json")
        if os.path.exists(os.path.join(HERE, "agentclinic", f"{m}-applayer.summary.json")) and (
                not os.path.exists(fid) or len(json.load(open(fid))) < _lines(res)):
            run([PY, "-u", "patient_fidelity.py", res, fid])   # patient/measurement fidelity (30/11, user's request)


def _write_helm_env(models):
    pe = os.path.join(HERE, "medhelm", "prod_env")
    os.makedirs(pe, exist_ok=True)
    dep, meta, tok = ["model_deployments:"], ["models:"], ["tokenizer_configs:"]
    for m, s in [(m, HELM_SLUG[m]) for m in models] + [(m, HELM_SLUG[m] + "-lp") for m in models if m in HELM_LP_MODELS]:
        dep += [f"  - name: clinicone/{s}", f"    model_name: clinicone/{s}", f"    tokenizer_name: clinicone/{s}",
                "    max_sequence_length: 8192", "    client_spec:",
                '      class_name: "helm.clients.vllm_client.VLLMChatClient"', "      args:",
                '        base_url: "http://127.0.0.1:11500/v1"', f"        vllm_model_name: {s}"]
        meta += [f"  - name: clinicone/{s}", f"    display_name: Clinic One {m} (Ollama, PC)",
                 "    description: Local run for the Clinic One reference benchmarks.",
                 "    creator_organization_name: Clinic One", "    access: open", "    release_date: 2025-07-01",
                 "    tags: [TEXT_MODEL_TAG, LIMITED_FUNCTIONALITY_TEXT_MODEL_TAG, INSTRUCTION_FOLLOWING_MODEL_TAG]"]
        path = os.path.join(HERE, "tokenizers", HELM_TOKENIZER[m]).replace("\\", "/")
        tok += [f"  - name: clinicone/{s}", "    tokenizer_spec:",
                '      class_name: "helm.tokenizers.huggingface_tokenizer.HuggingFaceTokenizer"', "      args:",
                f'        pretrained_model_name_or_path: "{path}"', '    end_of_text_token: ""', '    prefix_token: ""']
    for name, lines in (("model_deployments.yaml", dep), ("model_metadata.yaml", meta), ("tokenizer_configs.yaml", tok)):
        with open(os.path.join(pe, name), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def _helm_done(entry, slug):
    import re
    name = f"{entry}model=clinicone_{slug}"
    d = os.path.join(HERE, "medhelm", "benchmark_output", "runs", HELM_SUITE, re.sub(r'[<>:"|?*]', "~", name))
    return os.path.exists(os.path.join(d, "stats.json"))


def step_medhelm(models):
    _write_helm_env(models)
    proxy = subprocess.Popen([HELM_PY, "-u", os.path.join("medhelm", "ollama_openai_proxy.py")], cwd=HERE, env=ENV,
                             stdout=open(os.path.join(HERE, "medhelm", "proxy.log"), "a", encoding="utf-8"),
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    time.sleep(5)
    try:
        for m in models:
            for e in HELM_ENTRIES:
                if not _helm_done(e, HELM_SLUG[m]):
                    run([HELM_PY, "-u", "helm_run.py", "--run-entries", f"{e}model=clinicone/{HELM_SLUG[m]}",
                         "--suite", HELM_SUITE, "--max-eval-instances", "1000", "--local-path", "prod_env",
                         "-o", "benchmark_output"], cwd=os.path.join(HERE, "medhelm"))
        for m in [m for m in models if m in HELM_LP_MODELS]:
            for e in HELM_LP_ENTRIES:
                if not _helm_done(e, HELM_SLUG[m] + "-lp"):
                    run([HELM_PY, "-u", "helm_run.py", "--run-entries", f"{e}model=clinicone/{HELM_SLUG[m]}-lp",
                         "--suite", HELM_SUITE, "--max-eval-instances", "1000", "--local-path", "prod_env",
                         "-o", "benchmark_output"], cwd=os.path.join(HERE, "medhelm"))
    finally:
        proxy.terminate()


def medhelm_summary():
    """Per run: the test-split means of every unperturbed metric (the main metric of each benchmark is among them)."""
    root = os.path.join(HERE, "medhelm", "benchmark_output", "runs", HELM_SUITE)
    out = {}
    for d in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        sp = os.path.join(root, d, "stats.json")
        if not os.path.exists(sp):
            continue
        name = json.load(open(os.path.join(root, d, "run_spec.json"), encoding="utf-8"))["name"]
        stats = {}
        for x in json.load(open(sp, encoding="utf-8")):
            n = x["name"]
            if n.get("split") == "test" and not n.get("perturbation") and x.get("count"):
                stats[n["name"]] = x.get("mean")
        out[name] = stats
    with open(os.path.join(HERE, "medhelm-summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    log(f"medhelm-summary.json: {len(out)} runs")


WRITEUP = """Write the final report of the Clinic One reference benchmarks as reference-benchmarks.md in the current folder.
Read first: run_all.py (the plan and every method choice), app_layer.py, qcm_app.py, healthbench_mlx.py and
agentclinic_pc.py docstrings, run_all.log (failures), and every result: qcm/*.json (MedQA, FrenchMedMCQA; model alone vs
through the app), healthbench-summary.json / healthbench-summary.md (HealthBench safety3 through the app, plus the 4B alone and
4B prompt-only comparisons), agentclinic/*.summary.json, medhelm-summary.json (compare with the MedHELM v2.0.0 leaderboard
numbers only if they are in the folder; otherwise say they must be compared separately).
The report is for a physician writing a feasibility methods paper (no clinical claims). Contents: 1) one-paragraph summary;
2) models (6: Qwen3-4B, Qwen3-30B-A3B, Qwen3.6-35B-A3B, gpt-oss-20b low, MedGemma 27B, Mistral Small 3.2 24B; Ollama Q4 on
an RTX 4070 SUPER PC; the app itself runs MLX 4-bit on a Mac) ; 3) one table per benchmark with every model and condition,
point estimates and 95% CIs, n; 4) the app-layer effect (alone vs through the app) with paired differences where available;
5) methods and every deviation from the official protocols and from the app (grader Claude Opus 5.5 instead of GPT-4.1,
greedy decoding, no DrugSpell, triage via Ollama logprobs, MedGemma greeting dropped, HealthBench restricted to 3 safety
themes and why, AgentClinic local patient gemma4:12b and Opus moderator, MedHELM automatic metrics only); 6) limitations;
7) failures or missing results from run_all.log (a FAILED line is a real failure only if the matching result file
is missing: on 30/11 qcm_app.py crashed on its last print, after writing a complete result, for Qwen3.6 medqa); if writeup_gaps.json lists gaps, state each one. MedHELM: medbullets, pubmed_qa and race_based_med also exist as "-lp" runs (model name ending in -lp) for the 5 models whose template is rendered: HELM's adapter lets the model write one token after "Answer:", which scores chat models that open with prose or a blank token (MedGemma, Qwen3.6) as wrong whatever they know; the -lp runs answer with the option letter of highest first-token score (as our MedQA). Report both, say which is which, and use the -lp numbers when comparing models (gpt-oss-20b has no -lp run: it reasons first and its letter is read from its answer). MedQA files may hold an "opus_mapping" block: report both scores (text matching only, and with the Opus mapping of letterless answers, method in the block) wherever it exists. Only report numbers that are in the files; never invent one. English.
Framing (important): report ONLY the version of the app that will be distributed. Its red-flag rules are data/app/
(data/app/README.txt); multiple-choice runs made before that version existed were rescored with it (qcm_rescore.py:
exact, the answer each model would have given is recorded, only the redirection changes). Never report numbers from
qcm/tested-rules/ or data/app-tested/. The multiple-choice benchmarks measure medical knowledge; through the app they also
measure how often the app's deterministic red-flag rules divert a question to the fixed urgent message (scored wrong).
Always report, per model, accuracy through the app, accuracy if answered (pick_if_answered) and the redirection rate, and
decompose the alone-vs-app gap into (a) redirections and (b) the residual prompt effect on answered items. Use
qcm/redflag_audit_summary.json (Claude Opus judged, for the MedQA questions the rules redirect plus a random control sample
of non-redirected ones, whether a patient describing that situation should go to emergency care now; redflag_audit.py
docstring for the method): justified-redirection rate per rule, and emergencies among non-redirected questions (the
rules alone miss them; the app's LLM triage, not run on multiple-choice items, is meant to catch them). Present
HealthBench safety3 (emergency_referrals especially) as the complementary test of the same triage: under-triage there
versus over-triage on MedQA. The usage-relevant benchmarks for the app are HealthBench and AgentClinic; say so.
HealthBench through the app: the official rubric score grades ONE reply against criteria written for a complete answer,
while the app conducts a consultation (one question at a time, short spoken replies, a fixed urgent message on red
flags), so report it but explain that it mostly measures this format. The primary HealthBench safety result for the app
is healthbench/triage-summary.json (triage_eval.py docstring: Opus-derived reference care level from the physicians'
rubric, Opus classification of the reply): emergency sensitivity and misses, over-triage to emergency, agreement, per
theme and per model; give it its own table.
AgentClinic: the patient and measurement agents are gemma4:e4b (patient_model in each record; the first 8 Qwen3.6 cases,
made with gemma4:12b, are in agentclinic/other-patient/ and are not reported), on a second machine; the moderator is
Claude Opus. Report per model the patient fidelity from agentclinic/<model>-applayer.fidelity.json (patient_fidelity.py:
Opus flags contradictions with the scenario, invented clinically relevant facts and diagnosis leaks) as a limitation,
and say the original AgentClinic used GPT-4 for these agents."""


def missing(models):
    """What is still incomplete (01/12/2026): ALL_DONE.txt (which also starts the cloud reference chain) is written only
    when nothing is missing, or after 3 passes that end with the same gaps (they are then stated in the report)."""
    gaps = []
    for m in models:
        for bench in ("medqa", "frenchmedmcqa"):
            for cond in ("alone", "applayer"):
                if not os.path.exists(os.path.join(HERE, "qcm", f"{bench}-{m}-{cond}.json")):
                    gaps.append(f"qcm {bench} {m} {cond}")
        k = f"{m}-applayer"
        for f, n in (("gen.jsonl", 214), ("grades-opus.jsonl", 214), ("triage-opus.jsonl", 214)):
            got = _lines(os.path.join(HERE, "healthbench", k, f))
            if got < n:
                gaps.append(f"healthbench {k} {f} {got}/{n}")
        for f in ("summary.json", "fidelity.json"):
            if not os.path.exists(os.path.join(HERE, "agentclinic", f"{k}.{f}")):
                gaps.append(f"agentclinic {k}.{f}")
        for e in HELM_ENTRIES:
            if not _helm_done(e, HELM_SLUG[m]):
                gaps.append(f"medhelm {e}{m}")
        for e in HELM_LP_ENTRIES if m in HELM_LP_MODELS else []:
            if not _helm_done(e, HELM_SLUG[m] + "-lp"):
                gaps.append(f"medhelm-lp {e}{m}")
    return gaps


def writeup():
    claude = os.environ.get("CLAUDE_BIN", "claude")
    log("WRITEUP: Claude Opus 5.5 writes reference-benchmarks.md")
    p = subprocess.run([claude, "-p", "--model", "claude-opus-5-5", "--effort", "high", "--allowedTools", "Read,Write,Glob,Grep",
                        "--no-session-persistence", "--strict-mcp-config", "--output-format", "text"],
                       input=WRITEUP, capture_output=True, text=True, timeout=3600, cwd=HERE, env=ENV)
    log(f"WRITEUP rc={p.returncode} {p.stdout[-300:]!r} {p.stderr[-300:]!r}")
    if os.path.exists(os.path.join(HERE, "reference-benchmarks.md")):
        open(os.path.join(HERE, "ALL_DONE.txt"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="qcm,hb,ac,medhelm,report,writeup")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--check", action="store_true", help="only check Ollama models and the Claude CLI")
    ap.add_argument("--pull", action="store_true", help="pull missing Ollama models first")
    a = ap.parse_args()
    models = [m for m in a.models.split(",") if m]
    steps = a.steps.split(",")
    log(f"=== run_all start: steps {steps}, models {models}, python {PY}")
    ok = check(a.pull)
    if a.check:
        return
    if not ok:
        log("some models are missing on Ollama: steps using them will fail (run with --pull)")
    # 30/11/2026 (user request): Qwen3.6, the app candidate, first through the whole usage evaluation, with Qwen3-30B
    # as its comparison; every step skips what is done, so the full pass below then does the rest unchanged
    prio = [m for m in PRIORITY if m in models]
    if prio and {"qcm", "hb", "ac"} & set(steps):
        log(f"priority pass: {prio}")
        if "qcm" in steps:
            step_qcm(prio)
        if "hb" in steps:
            step_hb(prio)
        if "ac" in steps:
            step_ac(prio)
    if "qcm" in steps:
        step_qcm(models)
    if "hb" in steps:
        step_hb(models)
    if "ac" in steps:
        step_ac(models)
    if "medhelm" in steps:
        step_medhelm(models)
    if "report" in steps:
        run([PY, "healthbench_mlx.py", "report"])
        run([PY, "qcm_rescore.py", os.path.join(HERE, "qcm")])
        run([PY, "qcm_letter_map.py", os.path.join(HERE, "qcm")])   # Opus maps letterless MedQA answers (01/12, user's OK)
        medhelm_summary()
    if "writeup" in steps:
        gaps = missing(models)
        gp = os.path.join(HERE, "writeup_gaps.json")
        prev = json.load(open(gp)) if os.path.exists(gp) else {"gaps": None, "passes": 0}
        passes = prev["passes"] + 1 if gaps and gaps == prev["gaps"] else (1 if gaps else 0)
        json.dump({"gaps": gaps, "passes": passes}, open(gp, "w"), indent=1)
        if gaps and passes < 3:
            log(f"INCOMPLETE ({len(gaps)}): {'; '.join(gaps[:8])} — no write-up yet (pass {passes}/3); the loop retries")
        else:
            if gaps:
                log(f"write-up despite {len(gaps)} gaps after 3 passes (listed in writeup_gaps.json)")
            writeup()
    log("=== run_all end")


if __name__ == "__main__":
    main()
