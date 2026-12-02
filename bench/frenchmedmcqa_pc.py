"""FrenchMedMCQA (Labrak et al., 2022; DEFT 2023): French pharmacy-exam MCQs, 5 options, ONE OR MORE correct answers.
Test set: 622 questions (data/frenchmedmcqa/raw/test.json, from the dataset's DEFT-2023-FULL.zip; no loader code run).
Zero-shot, greedy, on the PC's Ollama (ollama_backend.py, same raw-template path as the other benchmarks): the model
writes the letters of the correct answers; letters a–e are parsed from its reply. Metrics as in the paper:
EMR (exact match ratio: the predicted set equals the gold set) and Hamming score (|pred ∩ gold| / |pred ∪ gold|), with a
Wilson 95% CI for EMR and a bootstrap 95% CI for Hamming.
--app: preceded by the app's FRENCH doctor system prompt (app_prompt.system_prompt("fr"), checked identical to the prompt
the app sends in the ECOS runs, outside the patient record).
Usage: .venv-mlx/bin/python frenchmedmcqa_pc.py <repo> [--app] [--limit N]  -> frenchmedmcqa-pc-<model>[-app].json"""
import argparse
import json
import math
import os
import random
import re
import time

import ollama_backend as ob

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.join(HERE, "data", "frenchmedmcqa", "raw", "test.json")
INSTR = ("Réponds à la question à choix multiples suivante. Une ou plusieurs propositions peuvent être exactes. "
         "Donne uniquement les lettres des propositions exactes, séparées par des virgules (par exemple : A, C).")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def parse(text):
    head = text.strip().split("\n")[0]
    return sorted(set(x.lower() for x in re.findall(r"\b([A-Ea-e])\b", head)))


def hamming(p, g):
    p, g = set(p), set(g)
    return len(p & g) / len(p | g) if p | g else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--app", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    name = "pc-" + a.repo.split("/")[-1] + ("-app" if a.app else "")
    out_p = os.path.join(HERE, f"frenchmedmcqa-{name}.json")
    part = out_p.replace(".json", ".partial.json")
    qs = json.load(open(TEST))[:a.limit] if a.limit else json.load(open(TEST))
    sysp = []
    if a.app:
        import app_prompt
        sysp = [{"role": "system", "content": app_prompt.system_prompt("fr")}]
    tok = ob.tokenizer(a.repo)
    out = json.load(open(part)) if os.path.exists(part) else []
    t0 = time.time()
    for i in range(len(out), len(qs)):
        q = qs[i]
        opts = "\n".join(f"{k.upper()}. {v}" for k, v in q["answers"].items())
        msgs = sysp + [{"role": "user", "content": f"{INSTR}\n\n{q['question']}\n\n{opts}"}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False) + "Réponse :"
        text = ob.generate(a.repo, prompt, 24)[0]
        pred, gold = parse(text), sorted(q["correct_answers"])
        out.append({"i": i, "id": q["id"], "reply": text, "pred": pred, "gold": gold, "exact": pred == gold,
                    "hamming": hamming(pred, gold)})
        if (i + 1) % 50 == 0:
            json.dump(out, open(part, "w"))
            print(f"  {i + 1}: EMR {sum(x['exact'] for x in out) / len(out):.3f} ({time.time() - t0:.0f} s)", flush=True)
    n = len(out)
    k = sum(x["exact"] for x in out)
    hs = [x["hamming"] for x in out]
    rng = random.Random(0)
    boots = sorted(sum(hs[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000))
    res = {"model": a.repo, "backend": "ollama " + ob.TAGS[a.repo], "condition": "app (fr)" if a.app else "model alone",
           "n": n, "emr": k / n, "emr_ci95": list(wilson(k, n)), "hamming": sum(hs) / n,
           "hamming_ci95": [boots[50], boots[1949]], "unparsed": sum(not x["pred"] for x in out), "answers": out}
    json.dump(res, open(out_p, "w"), indent=1, ensure_ascii=False)
    if os.path.exists(part):
        os.remove(part)
    print(f"FRENCHMEDMCQA {name}: EMR {100 * k / n:.1f}% (CI {100 * res['emr_ci95'][0]:.1f}–{100 * res['emr_ci95'][1]:.1f}), "
          f"Hamming {100 * res['hamming']:.1f}% (CI {100 * boots[50]:.1f}–{100 * boots[1949]:.1f}), unparsed {res['unparsed']}", flush=True)


if __name__ == "__main__":
    main()
