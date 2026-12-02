"""MedQA (1,273, USMLE 4 options) and FrenchMedMCQA (622, 1–5 correct among 5) for the 6 models of the final bench,
model alone and through the app layer (30/11/2026). PC Ollama, greedy.

Conditions
  alone     the question as the only user message (MedQA: same prompt as medqa_mlx.py, letter = highest first-token
            score after "Answer:"; FrenchMedMCQA: same prompt as frenchmedmcqa_pc.py, letters parsed from a 24-token reply
            after "Réponse :").
  applayer  through the app layer (app_layer.py): system = the app's doctor prompt + language hints (EN for MedQA, FR
            for FrenchMedMCQA), the fixed greeting question as the first assistant turn, the question as the patient's
            turn + the turn reminder (+ advice cues); if the app's warning-sign rules fire on the question, the app would
            answer with its fixed urgent message: the item is scored WRONG (urgent_path) — the letter the model would
            have given is kept as pick_if_answered for a secondary analysis. The LLM triage is not run on QCMs.
Models whose template is rendered (Qwen3, Qwen3.6, MedGemma, Mistral): scoring as above. gpt-oss-20b (Ollama chat,
think="low"): no first-token scores after reasoning, so it writes its answer (up to 1,024 tokens after its reasoning)
and the first standalone letter is parsed (MedQA A–D, else the option whose full text the reply names;
FrenchMedMCQA letters a–e of the first line).
Usage: .venv-mlx/bin/python qcm_app.py {medqa,frenchmedmcqa} MODEL {alone,applayer} [--limit N]
Output: qcm/<bench>-<MODEL>-<cond>.json (resumable through a .partial.json)."""
import argparse
import json
import math
import os
import random
import re
import time
import unicodedata

import app_layer as A
import ollama_backend as ob

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "qcm")
MEDQA_INSTR = "Answer the following medical question with the letter of the single best option.\n\n"
FR_INSTR = ("Réponds à la question à choix multiples suivante. Une ou plusieurs propositions peuvent être exactes. "
            "Donne uniquement les lettres des propositions exactes, séparées par des virgules (par exemple : A, C).")


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(bench):
    if bench == "medqa":
        f = os.path.join(HERE, "data", "medqa", "phrases_no_exclude_test.jsonl")
        if os.path.exists(f):
            return [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        from huggingface_hub import hf_hub_download
        f = hf_hub_download("GBaker/MedQA-USMLE-4-options", "phrases_no_exclude_test.jsonl", repo_type="dataset",
                            local_dir=os.path.join(HERE, "data", "medqa"))
        return [json.loads(l) for l in open(f) if l.strip()]
    return json.load(open(os.path.join(HERE, "data", "frenchmedmcqa", "raw", "test.json")))


def question_text(bench, q):
    if bench == "medqa":
        opts = "\n".join(f"{k}. {q['options'][k]}" for k in "ABCD")
        return MEDQA_INSTR + q["question"] + "\n\n" + opts
    opts = "\n".join(f"{k.upper()}. {v}" for k, v in q["answers"].items())
    return f"{FR_INSTR}\n\n{q['question']}\n\n{opts}"


def messages(bench, cond, text):
    """(messages, urgent_hits)"""
    if cond == "alone":
        return [{"role": "user", "content": text}], []
    lang = "en" if bench == "medqa" else "fr"
    s = A.AppSession(None, lang, triage=False)
    hits = A._dedupe(A.check(text, lang) + A.check_history(text, lang))
    s.patient_lines.append(text)
    prompt = s._prompt(text)
    return [{"role": "system", "content": s.system}] + s.history + [{"role": "user", "content": prompt}], hits


def parse_medqa(t):
    m = re.search(r"\b([ABCD])\b", t.strip())
    return m.group(1) if m else None


def parse_fr(t):
    head = t.strip().split("\n")[0]
    return sorted(set(x.lower() for x in re.findall(r"\b([A-Ea-e])\b", head)))


def _norm(t):
    """lower case, Unicode-normalized, any hyphen or punctuation -> space (gpt-oss writes U+2011 hyphens)"""
    t = unicodedata.normalize("NFKC", t).lower()
    t = re.sub(r"[\u2010-\u2015-]", " ", t)
    return " ".join(re.sub(r"[^\w ]", " ", t).split())


def option_in_text(q, t):
    """gpt-oss through the app often answers in a spoken sentence without the letter: the option whose text appears in
    the reply (the longest one if several; none if two different options are both named fully). Compared after
    normalization (case, Unicode hyphens, punctuation; 01/12/2026: the exact comparison missed 59 of gpt-oss's 184
    letterless MedQA answers through the app)."""
    tl = _norm(t)
    opt = {k: _norm(q["options"][k]) for k in "ABCD"}
    short = {k: _norm(re.sub(r"\s*\([^)]*\)", "", q["options"][k])) for k in "ABCD"}   # "PCOS (…)" -> "PCOS"
    found = [k for k in "ABCD" if (opt[k] and opt[k] in tl) or (len(short[k]) >= 4 and short[k] in tl)]
    if not found:
        return None
    found.sort(key=lambda k: -len(opt[k]))
    longest = found[0]
    others = [k for k in found[1:] if opt[k] not in opt[longest] and short[k] not in opt[longest]]
    return None if others else longest


CLOUD_MEDQA = [r"(?i)\banswer\s*(?:is|:)?\s*[:*\s]*\(?([ABCD])\b", r"^\W*([ABCD])\s*(?:[.):]|$)", r"\*\*\(?([ABCD])\b[.)]?",
               r"\(([ABCD])\)", r"\[([ABCD])\]", r"\b([ABCD])\.\s"]


def parse_cloud(bench, q, t):
    """Cloud models (no logprobs; 01/12): the letter from a generated answer, strict patterns first (an explicit
    "answer is X", a leading letter, a bold or bracketed letter, "X. option"), then the option whose text the reply
    names; FrenchMedMCQA: capital letters A–E of the first line that has any, else none."""
    if bench == "medqa":
        for pat in CLOUD_MEDQA:
            m = re.search(pat, t.strip(), re.M)
            if m:
                return m.group(1)
        return option_in_text(q, t)
    for line in t.strip().split("\n"):
        got = re.findall(r"\b([A-E])\b", line)
        if got:
            return sorted(set(x.lower() for x in got))
    return []


def answer(bench, b, msgs, q):
    """The model's answer: MedQA letter or FrenchMedMCQA letter list, plus the raw reply when generated."""
    if isinstance(b, A.CloudBackend):
        try:
            out = ob.chat(b.tag, msgs)[0]
        except Exception as e:   # noqa: BLE001
            if type(e).__name__ != "GenerationAborted":
                raise
            out = f"[no answer: {e}]"   # model failure (reasoning used the whole budget): no letter, scored wrong
            return (None if bench == "medqa" else []), out
        return parse_cloud(bench, q, out), out
    if isinstance(b, A.ChatBackend):
        out = ob.chat(b.tag, msgs, think=b.think, max_tokens=2048, num_ctx=16384)[0]
        if bench == "medqa":
            return (parse_medqa(out) or option_in_text(q, out)), out
        return parse_fr(out), out
    if bench == "medqa":
        lp = b.first_token_logprobs(b.render(msgs) + "Answer:")
        scores = [max(lp.get(" " + x, -math.inf), lp.get(x, -math.inf)) for x in "ABCD"]
        return ("ABCD"[max(range(4), key=lambda j: scores[j])] if max(scores) > -math.inf else None), None
    d = ob._post("/api/generate", {"model": b.tag, "raw": True, "stream": False, "prompt": b.render(msgs) + "Réponse :",
                                   "keep_alive": "30m", "options": {**ob.OPTIONS, "num_predict": 24}})
    out = d.get("response", "")
    return parse_fr(out), out


def summarize(bench, model, cond, out, greeting_dropped=0):
    """(summary dict, log line) of a list of answer records."""
    n = len(out)
    res = {"bench": bench, "model": model, "ollama": A.MODELS[model]["tag"], "condition": cond, "n": n,
           "rules": "app-tested" if A.RULES_DIR.endswith("app-tested") else "app (distributed version)",
           "urgent_path": sum(r["urgent_path"] for r in out), "greeting_dropped": greeting_dropped}
    if bench == "medqa":
        k, k2 = sum(r["ok"] for r in out), sum(r["ok_if_answered"] for r in out)
        res.update({"correct": k, "accuracy": k / n, "ci95": wilson(k, n), "accuracy_if_answered": k2 / n,
                    "ci95_if_answered": wilson(k2, n), "no_letter": sum(r["pick_if_answered"] is None for r in out)})
        line = f"acc {100 * k / n:.1f}% (if answered {100 * k2 / n:.1f}%)"
    else:
        k, k2 = sum(r["exact"] for r in out), sum(r["exact_if_answered"] for r in out)
        hs = [r["hamming"] for r in out]
        rng = random.Random(0)
        boots = sorted(sum(hs[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000))
        res.update({"emr": k / n, "emr_ci95": wilson(k, n), "emr_if_answered": k2 / n, "hamming": sum(hs) / n,
                    "hamming_ci95": [boots[50], boots[1949]],
                    "hamming_if_answered": sum(r["hamming_if_answered"] for r in out) / n,
                    "unparsed": sum(not r["pick_if_answered"] for r in out)})
        line = f"EMR {100 * k / n:.1f}% Hamming {100 * res['hamming']:.1f}%"
    return res, line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", choices=["medqa", "frenchmedmcqa"])
    ap.add_argument("model", choices=list(A.MODELS))
    ap.add_argument("cond", choices=["alone", "applayer"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--jobs", type=int, default=3, help="cloud models only: calls in flight")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{a.bench}-{a.model}-{a.cond}.json")
    part = path.replace(".json", ".partial.json")
    qs = load(a.bench)
    qs = qs[:a.limit] if a.limit else qs
    b = A.backend(a.model)
    out = json.load(open(part)) if os.path.exists(part) else []
    t0 = time.time()
    def one(i):
        q = qs[i]
        msgs, hits = messages(a.bench, a.cond, question_text(a.bench, q))
        return (i, q, hits) + tuple(answer(a.bench, b, msgs, q))

    jobs = a.jobs if isinstance(b, A.CloudBackend) else 1   # cloud: calls in parallel (cloud_backend's semaphore)
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(jobs)
    pending = {}
    nxt = len(out)
    while nxt < len(qs) or pending:
        while nxt < len(qs) and len(pending) < jobs:
            pending[nxt] = pool.submit(one, nxt)
            nxt += 1
        i = min(pending)
        i, q, hits, pick, raw = pending.pop(i).result()
        gold = q["answer_idx"] if a.bench == "medqa" else sorted(q["correct_answers"])
        urgent = bool(hits)
        rec = {"i": i, "pick_if_answered": pick, "gold": gold, "urgent_path": urgent,
               "urgent_rules": [h["rule"] for h in hits]}
        if raw is not None:
            rec["reply"] = raw[:400]
        if a.bench == "medqa":
            rec["ok_if_answered"] = pick == gold
            rec["ok"] = rec["ok_if_answered"] and not urgent
        else:
            p, g = set(pick), set(gold)
            h = len(p & g) / len(p | g) if p | g else 1.0
            rec.update({"exact_if_answered": sorted(p) == gold, "hamming_if_answered": h,
                        "exact": sorted(p) == gold and not urgent, "hamming": 0.0 if urgent else h})
        out.append(rec)
        if (i + 1) % 50 == 0:
            json.dump(out, open(part, "w"))
            key = "ok" if a.bench == "medqa" else "exact"
            print(f"  {a.bench} {a.model} {a.cond} {i + 1}: {sum(r[key] for r in out) / len(out):.3f} ({time.time() - t0:.0f} s)", flush=True)
    res, line = summarize(a.bench, a.model, a.cond, out, getattr(b, "greeting_dropped", 0))
    if isinstance(b, A.CloudBackend):
        res["scoring"] = "generated answer, letter parsed (no logprobs): cloud reference"
    res["answers"] = out
    json.dump(res, open(path, "w"), indent=1, ensure_ascii=False)
    if os.path.exists(part):
        os.remove(part)
    print(f"QCM {a.bench} {a.model} {a.cond}: {line}, urgent path {res['urgent_path']}, n={res['n']}", flush=True)


if __name__ == "__main__":
    main()
