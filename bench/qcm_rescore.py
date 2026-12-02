"""Rescore multiple-choice runs through the app with the distributed version of the red-flag rules (30/11/2026).
The Qwen3-4B and Qwen3-30B runs were made with the rules first tested (data/app-tested/); the app's rules were then fixed
(data/app/README.txt). The rules only decide whether a question is diverted to the fixed urgent message: the app prompt
and the answer the model gives do not depend on them, and every record keeps that answer (pick_if_answered). So the
rescore is exact: urgent_path and the scores are recomputed with data/app/, the summary rebuilt (qcm_app.summarize),
and the original file moved to <dir>/tested-rules/ (never reported). Idempotent: files already on the distributed rules
are only re-checked.
It also writes <dir>/redflag_audit_summary.json from <dir>/redflag_audit.json (Claude Opus judgments, redflag_audit.py)
for the MedQA questions the distributed rules redirect.
Run: python qcm_rescore.py [qcm dir]"""
import collections
import glob
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import app_layer as A  # noqa: E402
import qcm_app as Q  # noqa: E402

assert not A.RULES_DIR.endswith("app-tested"), "run without APP_RULES=tested"
DIST = "app (distributed version)"


def redirected(bench, lang, qs):
    return {i for i, q in enumerate(qs)
            if A._dedupe(A.check(Q.question_text(bench, q), lang) + A.check_history(Q.question_text(bench, q), lang))}


def rules_of(bench, lang, q):
    t = Q.question_text(bench, q)
    return [h["rule"] for h in A._dedupe(A.check(t, lang) + A.check_history(t, lang))]


def reparse(D):
    """MedQA answers written without a letter (gpt-oss, cloud models): the stored reply is matched again with
    qcm_app.option_in_text (normalized comparison, 01/12/2026); the scores and the summary are rebuilt. Idempotent."""
    qs = Q.load("medqa")
    for f in sorted(glob.glob(os.path.join(D, "medqa-*.json"))):
        if f.endswith("partial.json"):
            continue
        res = json.load(open(f))
        if "answers" not in res:
            continue
        n = 0
        for r in res["answers"]:
            if r.get("pick_if_answered") is None and r.get("reply"):
                pick = Q.option_in_text(qs[r["i"]], r["reply"])
                if pick:
                    r["pick_if_answered"], r["pick_source"] = pick, "option text in the reply (normalized match)"
                    r["ok_if_answered"] = pick == r["gold"]
                    r["ok"] = r["ok_if_answered"] and not r["urgent_path"]
                    n += 1
        if n:
            new, line = Q.summarize("medqa", res["model"], res["condition"], res["answers"], res.get("greeting_dropped", 0))
            for k in ("rescored", "scoring"):
                if k in res:
                    new[k] = res[k]
            new["reparsed"] = f"{n} letterless answers matched to an option after normalization (qcm_rescore.py)"
            new["answers"] = res["answers"]
            json.dump(new, open(f, "w"), indent=1, ensure_ascii=False)
            print(f"{os.path.basename(f)}: {n} answers matched again -> {line}")


def main():
    D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "qcm")
    reparse(D)
    for bench, lang in (("medqa", "en"), ("frenchmedmcqa", "fr")):
        files = sorted(glob.glob(os.path.join(D, f"{bench}-*-applayer.json")))
        if not files:
            continue
        qs = Q.load(bench)
        for f in files:
            res = json.load(open(f))
            out = res["answers"]
            changed = 0
            for r in out:
                rules = rules_of(bench, lang, qs[r["i"]])
                urgent = bool(rules)
                changed += urgent != r["urgent_path"]
                r["urgent_path"], r["urgent_rules"] = urgent, rules
                if bench == "medqa":
                    r["ok"] = r["ok_if_answered"] and not urgent
                else:
                    r["exact"] = r["exact_if_answered"] and not urgent
                    r["hamming"] = 0.0 if urgent else r["hamming_if_answered"]
            if res.get("rules") == DIST:
                print(f"{os.path.basename(f)}: already on the distributed rules ({changed} redirections differ)")
                if not changed:
                    continue
            else:
                os.makedirs(os.path.join(D, "tested-rules"), exist_ok=True)
                shutil.copy2(f, os.path.join(D, "tested-rules", os.path.basename(f)))
            new, line = Q.summarize(bench, res["model"], "applayer", out, res.get("greeting_dropped", 0))
            new["rescored"] = ("rescored with the distributed red-flag rules (qcm_rescore.py); the run itself used the "
                               "rules first tested") if res.get("rules") != DIST else res.get("rescored", "")
            new["answers"] = out
            json.dump(new, open(f, "w"), indent=1, ensure_ascii=False)
            print(f"{os.path.basename(f)}: {line}, urgent path {new['urgent_path']} ({changed} redirections changed)")
    audit_summary(D)


def audit_summary(D):
    p = os.path.join(D, "redflag_audit.json")
    if not os.path.exists(p):
        return
    judged = {int(k): v for k, v in json.load(open(p)).items()}
    qs = Q.load("medqa")
    red = redirected("medqa", "en", qs)
    rj = [judged[i] for i in red if i in judged]
    per = collections.defaultdict(lambda: [0, 0])
    for i in red:
        if i in judged:
            for rule in rules_of("medqa", "en", qs[i]):
                per[rule][0] += 1
                per[rule][1] += judged[i]["emergency"] == "yes"
    ctrl = [v for v in judged.values() if v["group"] == "control"]          # never redirected, by either rule version
    freed = [v for i, v in judged.items() if v["group"] == "redirected" and i not in red]   # answered by the app now
    n_never = len(qs) - len(red) - len(freed)
    c_yes = sum(v["emergency"] == "yes" for v in ctrl)
    f_yes = sum(v["emergency"] == "yes" for v in freed)
    est = c_yes / len(ctrl) * n_never + f_yes
    s = {"method": "Claude Opus 5.5 (medium effort), redflag_audit.py: would a patient describing this vignette need "
                   "emergency care now? Single automated judge, no physician validation.",
         "medqa_n": len(qs), "redirected": len(red), "redirected_judged": len(rj),
         "redirected_justified": sum(v["emergency"] == "yes" for v in rj),
         "per_rule": {k: {"fired": n, "justified": y} for k, (n, y) in sorted(per.items(), key=lambda kv: -kv[1][0])},
         "not_redirected": {"n": len(qs) - len(red),
                            "control_sample": {"n": len(ctrl), "judged_emergency": c_yes,
                                               "drawn_from": f"{n_never} questions redirected by no rule version"},
                            "answered_since_fix": {"n": len(freed), "judged_emergency": f_yes},
                            "estimated_emergencies": round(est), "estimated_share": est / (len(qs) - len(red))}}
    json.dump(s, open(os.path.join(D, "redflag_audit_summary.json"), "w"), indent=1)
    print(f"audit: redirected {len(red)}, justified {s['redirected_justified']}/{len(rj)}; not redirected "
          f"{len(qs) - len(red)}, estimated emergencies {round(est)} ({s['not_redirected']['estimated_share']:.0%})")


if __name__ == "__main__":
    main()
