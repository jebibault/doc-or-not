"""MedQA (USMLE, 4 options, test set of 1,273 questions) on the local MLX models (30/11/2026): the knowledge anchor of
the ECOS benchmark (a model can know its medicine and still run a poor consultation). Zero-shot, no reasoning: the
answer is the option letter with the highest next-token probability after the chat template's generation prompt and
« Answer: » (no sampling, so the result is deterministic).
Data: GBaker/MedQA-USMLE-4-options, phrases_no_exclude_test.jsonl (downloaded once into data/).
Usage: .venv-mlx/bin/python medqa_mlx.py <repo or folder> [...] [--limit N]
Writes medqa-<model>.json (per-question answers) and prints the accuracy with its 95% Wilson interval.
Shared Mac (30/11): runs in chunks of 25 questions behind mac_gate (no ECOS run, user idle >= 120 s or night); the model
is unloaded while waiting; progress is kept in medqa-<model>.partial.json so a restart resumes (scoring unchanged).
--app (30/11, "through the app"): the same question and scoring, preceded by the app's English doctor system prompt
(app_prompt.py); writes medqa-<model>-app.json.
--pc (30/11, user's decision): the same prompts and scoring on the PC's Ollama (Q4_K_M GGUF of the same models, see
ollama_backend.py): the letter scores are the logprobs of " A".."D" / "A".."D" among the top-20 next tokens (a letter
outside the top 20 counts as -inf); writes medqa-pc-<model>[-app].json."""
import argparse
import json
import math
import os
import time

import mlx.core as mx
from huggingface_hub import hf_hub_download
from mlx_lm import load

import mac_gate

HERE = os.path.dirname(os.path.abspath(__file__))


def questions():
    f = hf_hub_download("GBaker/MedQA-USMLE-4-options", "phrases_no_exclude_test.jsonl", repo_type="dataset",
                        local_dir=os.path.join(HERE, "data", "medqa"))
    return [json.loads(line) for line in open(f) if line.strip()]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def run(repo, qs, limit, app=False):
    name = repo.rstrip("/").split("/")[-1] + ("-app" if app else "")
    sysp = []
    if app:
        import app_prompt
        sysp = [{"role": "system", "content": app_prompt.system_prompt()}]
    part = os.path.join(HERE, f"medqa-{name}.partial.json")
    out = json.load(open(part)) if os.path.exists(part) else []
    ok = sum(a["ok"] for a in out)
    letters = ["A", "B", "C", "D"]
    model = tok = None
    t0 = time.time()
    todo = qs[:limit] if limit else qs
    for i in range(len(out), len(todo)):
        q = todo[i]
        if i % 25 == 0 or model is None:
            if mac_gate.busy():
                if model is not None:
                    del model
                    model = None
                    mx.clear_cache()
                json.dump(out, open(part, "w"))
                mac_gate.wait_free()
            if model is None:
                model, tok = load(repo)
                ids = [tok.encode(" " + x, add_special_tokens=False)[-1] for x in letters]
                ids_nospace = [tok.encode(x, add_special_tokens=False)[-1] for x in letters]
            json.dump(out, open(part, "w"))
        opts = "\n".join(f"{k}. {q['options'][k]}" for k in letters)
        msg = sysp + [{"role": "user", "content": "Answer the following medical question with the letter of the single best "
                "option.\n\n" + q["question"] + "\n\n" + opts}]
        prompt = tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False,
                                         enable_thinking=False) + "Answer:"
        x = mx.array(tok.encode(prompt, add_special_tokens=False))[None]
        logits = model(x)[0, -1]
        scores = [max(logits[a].item(), logits[b].item()) for a, b in zip(ids, ids_nospace)]
        pick = letters[max(range(4), key=lambda j: scores[j])]
        good = pick == q["answer_idx"]
        ok += good
        out.append({"i": i, "pick": pick, "answer": q["answer_idx"], "ok": good})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}: {ok / (i + 1):.3f} ({time.time() - t0:.0f} s)", flush=True)
    n = len(out)
    lo, hi = wilson(ok, n)
    json.dump({"model": repo, "condition": "app" if app else "model alone", "n": n, "correct": ok, "accuracy": ok / n, "ci95": [lo, hi], "answers": out},
              open(os.path.join(HERE, f"medqa-{name}.json"), "w"), indent=1)
    print(f"MEDQA {name}: {ok}/{n} = {100 * ok / n:.1f}% (95% CI {100 * lo:.1f}–{100 * hi:.1f}), {time.time() - t0:.0f} s", flush=True)
    if os.path.exists(part):
        os.remove(part)
    del model
    mx.clear_cache()


def run_pc(repo, qs, limit, app=False):
    import ollama_backend as ob
    name = "pc-" + repo.rstrip("/").split("/")[-1] + ("-app" if app else "")
    sysp = []
    if app:
        import app_prompt
        sysp = [{"role": "system", "content": app_prompt.system_prompt()}]
    part = os.path.join(HERE, f"medqa-{name}.partial.json")
    out = json.load(open(part)) if os.path.exists(part) else []
    ok = sum(a["ok"] for a in out)
    tok = ob.tokenizer(repo)
    letters = ["A", "B", "C", "D"]
    todo = qs[:limit] if limit else qs
    t0 = time.time()
    for i in range(len(out), len(todo)):
        q = todo[i]
        opts = "\n".join(f"{k}. {q['options'][k]}" for k in letters)
        msg = sysp + [{"role": "user", "content": "Answer the following medical question with the letter of the single best "
                       "option.\n\n" + q["question"] + "\n\n" + opts}]
        prompt = tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False,
                                         enable_thinking=False) + "Answer:"
        lp = ob.next_token_logprobs(repo, prompt)
        scores = [max(lp.get(" " + x, -math.inf), lp.get(x, -math.inf)) for x in letters]
        pick = letters[max(range(4), key=lambda j: scores[j])] if max(scores) > -math.inf else None
        good = pick == q["answer_idx"]
        ok += good
        out.append({"i": i, "pick": pick, "answer": q["answer_idx"], "ok": good})
        if (i + 1) % 50 == 0:
            json.dump(out, open(part, "w"))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}: {ok / (i + 1):.3f} ({time.time() - t0:.0f} s)", flush=True)
    n = len(out)
    lo, hi = wilson(ok, n)
    json.dump({"model": repo, "backend": "ollama " + ob.TAGS[repo], "condition": "app" if app else "model alone",
               "n": n, "correct": ok, "accuracy": ok / n, "ci95": [lo, hi], "no_letter": sum(a["pick"] is None for a in out),
               "answers": out}, open(os.path.join(HERE, f"medqa-{name}.json"), "w"), indent=1)
    print(f"MEDQA {name}: {ok}/{n} = {100 * ok / n:.1f}% (95% CI {100 * lo:.1f}–{100 * hi:.1f}), {time.time() - t0:.0f} s", flush=True)
    if os.path.exists(part):
        os.remove(part)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--app", action="store_true")
    ap.add_argument("--pc", action="store_true")
    a = ap.parse_args()
    qs = questions()
    for m in a.models:
        (run_pc if a.pc else run)(m, qs, a.limit, a.app)


if __name__ == "__main__":
    main()
