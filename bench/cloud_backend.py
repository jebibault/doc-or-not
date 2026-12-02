"""Cloud reference models for the reference benchmarks (01/12/2026, user's request: « Fable 5.2 et Astra 6.2 avec le
même juge que les autres »). Reported in a separate "cloud reference" table, never ranked with the local models.

  cloud:fable  Claude Fable 5.2 through the Claude Code CLI (claude -p --model claude-fable-5-2), effort medium, no tools,
               no MCP, no settings, the given system prompt replacing Claude Code's.
  cloud:astra  GPT-6.2 Astra through the Codex CLI (codex exec -m gpt-6.2-astra), reasoning effort medium, read-only
               sandbox in an empty folder, web search disabled, no user config, ephemeral; the system prompt goes in as developer
               instructions (Codex keeps its own base instructions: a method difference).

  cloud:mistral  Mistral Large 4 through Mistral's API (api.mistral.ai, chat completions; added 01/12 at the user's
               request, key in ~/.config/clinicone/mistral_api_key, never logged), reasoning_effort medium, temperature 0,
               the conversation sent as real messages (no transcript), the final text without the thinking blocks.

Method differences with the local models (to state in the report):
  - no logprobs: QCM letters are parsed from a generated answer (the no-letter rate is reported);
  - sampling is the provider's (no temperature 0 / seed);
  - a multi-turn conversation is sent as one user message holding the transcript (the CLIs take one prompt), the
    model writing the next assistant turn; the system prompt stays a system prompt.
Calls are serialized per model by a semaphore (CLOUD_JOBS, default 3) and retried with backoff (rate limits)."""
import os
import subprocess
import tempfile
import threading
import time

CLAUDE_BIN = os.environ.get("CLAUDE_BIN", "claude")
def _codex_bin():
    """CODEX_BIN if it exists, else (Windows, 01/12: the ChatGPT app's plugin copy vanished after an update) the newest
    Codex app's codex.exe in WindowsApps, else "codex" on PATH."""
    import glob
    b = os.environ.get("CODEX_BIN")
    if b and os.path.exists(b):
        return b
    found = sorted(glob.glob(r"C:\Program Files\WindowsApps\OpenAI.Codex_*\app\resources\codex.exe"))
    return found[-1] if found else (b or "codex")


CODEX_BIN = _codex_bin()
EFFORT = os.environ.get("CLOUD_EFFORT", "medium")
NAMES = {"cloud:fable": "claude-fable-5-2", "cloud:astra": "gpt-6.2-astra", "cloud:mistral": "mistral-large-4"}
MISTRAL_KEY = os.path.expanduser("~/.config/clinicone/mistral_api_key")
# calls in flight per model (01/12: Mistral's API allows 1000 requests a minute and reasons slowly: 8; Astra 4)
_JOBS = {"cloud:fable": 3, "cloud:astra": 2, "cloud:mistral": 16}
_SEM = {k: threading.Semaphore(int(os.environ.get("CLOUD_JOBS_" + k.split(":")[1].upper()) or _JOBS[k])) for k in NAMES}
_EMPTY = tempfile.mkdtemp(prefix="cloud-bench-")
STATS = {"calls": 0, "seconds": 0.0, "failures": 0}
_LOCK = threading.Lock()


def render(messages):
    """(system, prompt): a lone user message is sent as is; a conversation becomes a transcript."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system") or None
    turns = [m for m in messages if m["role"] != "system"]
    if len(turns) == 1 and turns[0]["role"] == "user":
        return system, turns[0]["content"]
    lines = ["Here is the conversation so far:", ""]
    for m in turns:
        lines += [("USER" if m["role"] == "user" else "ASSISTANT") + ":", m["content"], ""]
    lines.append("Write the ASSISTANT's next reply to the last USER message. Output only the text of that reply, "
                 "with no label and no commentary.")
    return system, "\n".join(lines)


def _fable(system, prompt):
    cmd = [CLAUDE_BIN, "-p", "--model", NAMES["cloud:fable"], "--effort", EFFORT, "--tools", "",
           "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "", "--output-format", "text"]
    if system:
        cmd += ["--system-prompt", system]
    p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=300, cwd=_EMPTY)
    if p.returncode != 0 or not p.stdout.strip():
        raise RuntimeError(f"rc={p.returncode} {p.stderr[-300:]} {p.stdout[-300:]}")
    return p.stdout.strip()


def _astra(system, prompt):
    fd, out = tempfile.mkstemp(suffix=".txt", dir=_EMPTY)
    os.close(fd)
    cmd = [CODEX_BIN, "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
           "-s", "read-only", "-C", _EMPTY, "-m", NAMES["cloud:astra"], "-c", f"model_reasoning_effort={EFFORT}",
           "-c", 'web_search="disabled"',
           "--color", "never", "-o", out]
    if system:
        cmd += ["-c", "developer_instructions=" + _toml_str(system)]
    try:
        p = subprocess.run(cmd + ["-"], input=prompt, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=300, cwd=_EMPTY)
        text = open(out, encoding="utf-8").read().strip() if os.path.exists(out) else ""
        if p.returncode != 0 or not text:
            if "429" in p.stderr or "Too Many Requests" in p.stderr or "usage limit" in p.stderr.lower():
                raise RateLimited(f"Codex 429 {p.stderr[-200:]}")
            if "sign in again" in p.stderr or "refresh token" in p.stderr or "log out and sign in" in p.stderr:
                # 01/12 23:20 on the PC: the Codex login expired; only the user can sign in again: wait for it
                raise RateLimited("Codex login expired: run `codex login` on this machine")
            raise RuntimeError(f"rc={p.returncode} {p.stderr[-300:]}")
        return text
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"timed out after 300 s ({e})") from None
    finally:
        if os.path.exists(out):
            os.remove(out)


class RateLimited(RuntimeError):
    """The subscription's usage limit (Codex 429, 01/12 16:00 after ~430 Astra calls): wait, do not use up retries."""


RATE_WAIT = 900   # seconds between tries while rate-limited


class GenerationAborted(RuntimeError):
    """The model used its whole output budget on reasoning and gave no answer (deterministic at temperature 0): a model
    failure, not retried; same name as ollama_backend.GenerationAborted, handled by app_layer and qcm_app."""


NET_ERRORS = ("nodename nor servname", "Name or service not known", "ENOTFOUND", "Can't reach the API",
              "routing discovery timed out", "Network is unreachable", "Connection refused", "timed out",
              "Temporary failure in name resolution", "Reconnecting")


def _online():
    import socket
    try:
        socket.create_connection(("api.anthropic.com", 443), timeout=10).close()
        return True
    except OSError:
        return False


class OutOfCredit(RuntimeError):
    """Mistral refused for billing (credit spent): only the Mistral calls pause, on MISTRAL_PAUSE."""


MISTRAL_PAUSE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "MISTRAL_PAUSE")


def _mistral(messages):
    import json
    import urllib.error
    import urllib.request
    key = open(MISTRAL_KEY).read().strip()
    body = {"model": NAMES["cloud:mistral"], "temperature": 0, "reasoning_effort": EFFORT, "max_tokens": 16000,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages]}
    req = urllib.request.Request("https://api.mistral.ai/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        msg = e.read()[:300].decode("utf-8", "replace")
        if e.code == 402 or any(w in msg.lower() for w in ("credit", "billing", "payment", "insufficient", "quota")):
            raise OutOfCredit(f"HTTP {e.code} {msg}") from None
        raise RuntimeError(f"HTTP {e.code} {msg}") from None   # the key is never in the message
    c = d["choices"][0]["message"]["content"]
    text = c if isinstance(c, str) else "".join(x.get("text", "") for x in c if x.get("type") == "text")
    if not text.strip():
        fin = d["choices"][0].get("finish_reason")
        if fin == "length":
            raise GenerationAborted("no answer: reasoning used the whole output budget (16,000 tokens)")
        raise RuntimeError(f"empty reply, finish {fin}")
    return text.strip()


def _toml_str(s):
    return '"""' + s.replace("\\", "\\\\").replace('"""', '\\"\\"\\"') + '"""'


PAUSE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "CLOUD_PAUSE")   # quota guard: calls wait while it exists


def _pause_mistral(e):
    """credit spent (01/12, user: 10 € + 10 $ of credit): pause Mistral only, until MISTRAL_PAUSE is deleted after a
    top-up; the other cloud models go on"""
    with _LOCK:
        if not os.path.exists(MISTRAL_PAUSE):
            open(MISTRAL_PAUSE, "w").write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {e}\n"
                                           "Top up the Mistral credit, then delete this file to resume.\n")
            with open(os.path.join(os.path.dirname(MISTRAL_PAUSE), "cloud_queue.log"), "a") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + "MISTRAL PAUSED: credit spent; top up, then "
                        "delete MISTRAL_PAUSE to resume\n")
    while os.path.exists(MISTRAL_PAUSE):
        time.sleep(60)


def chat(tag, messages, max_tokens=None, **_):
    """Same return shape as ollama_backend.chat: (text, thinking, prompt_tokens, gen_tokens, finish, tok/s).
    max_tokens is not enforced by the CLIs; callers that cap length (the app's 450 tokens) keep their own cap.
    Failures: GenerationAborted is raised at once (a model failure); a network outage on the Mac waits for the
    connection without using up the retries (01/12 13:00-15:40 outage); spent Mistral credit pauses Mistral; anything
    else is retried with backoff (about 1.8 h in all)."""
    system, prompt = render(messages)
    delays = [30, 120, 300, 900, 1800, 3600]
    attempt = 0
    if tag == "cloud:mistral" and not os.path.exists(MISTRAL_KEY):   # the user saves the key on the machine (01/12)
        print(f"  [{tag}] waiting for the API key file {MISTRAL_KEY}", flush=True)
        while not os.path.exists(MISTRAL_KEY):
            time.sleep(60)
    while True:
        while os.path.exists(PAUSE) or (tag == "cloud:mistral" and os.path.exists(MISTRAL_PAUSE)):
            time.sleep(60)
        t0 = time.time()
        try:
            with _SEM[tag]:
                if tag == "cloud:mistral":
                    text = _mistral(messages)
                else:
                    text = (_fable if tag == "cloud:fable" else _astra)(system, prompt)
            with _LOCK:
                STATS["calls"] += 1
                STATS["seconds"] += time.time() - t0
            return text, "", 0, len(text.split()), "stop", 0.0
        except GenerationAborted:
            raise
        except OutOfCredit as e:
            _pause_mistral(e)
        except RateLimited as e:
            with _LOCK:
                STATS["rate_limited"] = STATS.get("rate_limited", 0) + 1
            print(f"  [{tag}] rate-limited ({str(e)[:60]}); waiting {RATE_WAIT // 60} min", flush=True)
            time.sleep(RATE_WAIT)
        except Exception as e:   # noqa: BLE001
            if any(w in str(e) for w in NET_ERRORS) and not _online():
                print(f"  [{tag}] network down ({str(e)[:80]}); waiting for it", flush=True)
                while not _online():
                    time.sleep(60)
                continue
            with _LOCK:
                STATS["failures"] += 1
            if attempt == len(delays):
                raise
            print(f"  [{tag}] call failed ({str(e)[:200]}); retry in {delays[attempt]} s", flush=True)
            time.sleep(delays[attempt])
            attempt += 1
