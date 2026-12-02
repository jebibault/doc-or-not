"""MedQA answers written without a letter (gpt-oss-20b through the app, cloud models): Claude Opus 5.5 (medium effort)
says which option the reply chooses, or "none" (01/12/2026, user's decision « Ok oui »). Opus only identifies the
chosen option, without judging it; correctness is still decided by the answer key.
Applies to the records whose text matching (qcm_app.option_in_text, normalized) finds no option. Every result file
then carries both scores: text matching only (the file's main fields, unchanged) and with the Opus mapping
("opus_mapping" block; per answer "pick_opus"). Batches of 20; cache <dir>/letter_map-opus.jsonl (idempotent, resumable).
Run after qcm_rescore.py: python qcm_letter_map.py [qcm dir]"""
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qcm_app as Q  # noqa: E402

CLAUDE = os.environ.get("CLAUDE_BIN", "claude")
BATCH = 20
PROMPT = """Each item below is a USMLE-style multiple-choice question (options A-D) and the reply a model gave, written \
as a sentence without the option letter. For each item, say which option the reply chooses: the letter whose option \
means the same thing as the answer the reply gives. Do NOT judge whether the answer is medically correct, and do not \
answer the question yourself. If the reply chooses no option, names several different options, or gives an answer \
that matches none of the options, say "none".
Answer only with a JSON list, one object per item, in order: [{"id": <id>, "letter": "A"|"B"|"C"|"D"|"none"}]

"""


def call(prompt):
    p = subprocess.run([CLAUDE, "-p", "--model", "claude-opus-5-5", "--effort", "medium", "--tools", "",
                        "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "",
                        "--output-format", "text"], input=prompt, capture_output=True, text=True,
                       encoding="utf-8", timeout=900)
    if p.returncode != 0:
        raise RuntimeError(f"rc={p.returncode} {p.stderr[-300:]}")
    m = re.search(r"\[.*\]", p.stdout, re.S)
    return json.loads(m.group(0))


def main():
    D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "qcm")
    cache_p = os.path.join(D, "letter_map-opus.jsonl")
    cache = {}
    if os.path.exists(cache_p):
        for line in open(cache_p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                cache[r["key"]] = r["letter"]
    qs = Q.load("medqa")
    files = [f for f in sorted(glob.glob(os.path.join(D, "medqa-*.json"))) if not f.endswith("partial.json")]
    for f in files:
        res = json.load(open(f, encoding="utf-8"))
        if "answers" not in res:
            continue
        name = os.path.basename(f)[:-5]
        todo = [r for r in res["answers"] if r.get("pick_if_answered") is None and r.get("reply")
                and not Q.option_in_text(qs[r["i"]], r["reply"]) and f"{name}:{r['i']}" not in cache]
        for b in range(0, len(todo), BATCH):
            batch = todo[b:b + BATCH]
            items = []
            for k, r in enumerate(batch):
                q = qs[r["i"]]
                opts = "\n".join(f"{x}. {q['options'][x]}" for x in "ABCD")
                items.append(f"### id {k}\nQuestion: {q['question']}\n{opts}\nReply: {r['reply']}")
            for attempt in range(3):
                try:
                    out = {int(o["id"]): str(o["letter"]).strip().upper() for o in call(PROMPT + "\n\n".join(items))}
                    break
                except Exception as e:   # noqa: BLE001
                    print(f"  {name} batch {b // BATCH}: {str(e)[:150]}; retry", flush=True)
            else:
                continue
            with open(cache_p, "a", encoding="utf-8") as c:
                for k, r in enumerate(batch):
                    letter = out.get(k, "NONE")
                    letter = letter if letter in ("A", "B", "C", "D") else None
                    cache[f"{name}:{r['i']}"] = letter
                    c.write(json.dumps({"key": f"{name}:{r['i']}", "letter": letter}) + "\n")
            print(f"  {name}: mapped {min(b + BATCH, len(todo))}/{len(todo)}", flush=True)
        n_map = n_none = 0
        for r in res["answers"]:
            key = f"{name}:{r['i']}"
            if r.get("pick_if_answered") is None and key in cache:
                r["pick_opus"] = cache[key]
                n_map += cache[key] is not None
                n_none += cache[key] is None
        picks = [r["pick_if_answered"] if r.get("pick_if_answered") is not None else r.get("pick_opus") for r in res["answers"]]
        n = len(picks)
        k_ans = sum(p == r["gold"] for p, r in zip(picks, res["answers"]))
        k_main = sum(p == r["gold"] and not r["urgent_path"] for p, r in zip(picks, res["answers"]))
        if n_map or n_none:
            res["opus_mapping"] = {
                "method": __doc__.split("Run after")[0].strip(),
                "mapped_by_opus": n_map, "opus_none": n_none,
                "no_letter_after_mapping": sum(p is None for p in picks),
                "correct": k_main, "accuracy": k_main / n, "ci95": Q.wilson(k_main, n),
                "accuracy_if_answered": k_ans / n, "ci95_if_answered": Q.wilson(k_ans, n)}
            json.dump(res, open(f, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
            print(f"{name}: text match {100 * res['accuracy']:.1f}% (if answered {100 * res['accuracy_if_answered']:.1f}%) | "
                  f"with Opus mapping {100 * k_main / n:.1f}% (if answered {100 * k_ans / n:.1f}%); "
                  f"{n_map} mapped, {n_none} none", flush=True)


if __name__ == "__main__":
    main()
