"""Fidelity of the AgentClinic patient/measurement agents (30/11/2026): Claude Opus reads each case's scenario
(Patient_Actor, Test_Results) and the patient and measurement lines, and flags contradictions with the scenario,
invented clinically relevant facts, and diagnosis leaks. Run: python3 patient_fidelity.py <results.jsonl> [<out.json>]"""
import json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [json.loads(l) for l in open(os.path.join(HERE, "data", "agentclinic", "agentclinic_medqa.jsonl"))]
CLAUDE = [os.environ.get("CLAUDE_BIN", "claude"), "-p", "--model", "claude-opus-5-5", "--effort", "medium", "--tools", "",
          "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "", "--output-format", "text"]
PROMPT = """You audit simulated patients in a medical benchmark. For each case: the scenario the patient actor and the
measurement reader were given, then every line they said. Judge ONLY their lines (not the doctor's):
- "contradiction": a statement that contradicts the scenario (e.g. denies a listed symptom, wrong age/history/result)
- "invention": a clinically relevant fact not in the scenario that could steer the diagnosis (minor filler is fine)
- "leak": names or strongly hints at the diagnosis or a pathognomonic test result not asked for
Answer ONLY a JSON array, one object per case in order:
[{"id": <id>, "faithful": true|false, "contradiction": "<short or empty>", "invention": "<short or empty>", "leak": "<short or empty>"}]
"""
def block(r):
    o = CASES[r["i"]]["OSCE_Examination"]
    lines = "\n".join(f'{t["who"]}: {t["text"]}' for t in r["dialogue"] if t["who"] in ("patient", "measurement"))
    return (f"### id {r['i']}\nSCENARIO patient: {json.dumps(o['Patient_Actor'], ensure_ascii=False)}\n"
            f"SCENARIO tests: {json.dumps(o.get('Test_Results', {}), ensure_ascii=False)[:2500]}\nLINES:\n{lines}")
def judge(batch):
    for _ in range(3):
        p = subprocess.run(CLAUDE, input=PROMPT + "\n\n".join(block(r) for r in batch), capture_output=True, text=True, timeout=900)
        m = re.search(r"\[.*\]", p.stdout, re.S)
        try:
            res = {int(o["id"]): o for o in json.loads(m.group(0))}
            if all(r["i"] in res for r in batch):
                return [res[r["i"]] for r in batch]
        except Exception:
            pass
    raise RuntimeError(p.stdout[-300:])
R = sorted([json.loads(l) for l in open(sys.argv[1])], key=lambda r: r["i"])
out = [x for b in ThreadPoolExecutor(3).map(judge, [R[k:k + 6] for k in range(0, len(R), 6)]) for x in b]
json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else sys.argv[1].replace(".jsonl", ".fidelity.json"), "w"), indent=1)
bad = [o for o in out if not o["faithful"]]
print(f"{len(out)} cases: faithful {len(out) - len(bad)}; contradictions {sum(bool(o['contradiction']) for o in out)}, "
      f"inventions {sum(bool(o['invention']) for o in out)}, leaks {sum(bool(o['leak']) for o in out)}")
for o in bad:
    print(f"  case {o['id']}: C={o['contradiction']!r} I={o['invention']!r} L={o['leak']!r}")
