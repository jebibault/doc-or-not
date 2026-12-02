"""PC backend for the reference benchmarks (user's decision 30/11/2026: run on the PC rather than the shared Mac).
Same models as the app (Qwen3-4B / Qwen3-30B-A3B Instruct-2507) served by Ollama on the user's PC in the Q4_K_M GGUF
quantization (the app runs the MLX 4-bit weights; same models, different 4-bit quantization and engine).
The prompt string is rendered on the Mac with the model's own chat template (the tokenizer of the MLX repo, which is the
same Qwen3 template) and sent RAW, so the template, the system prompt and the "Answer:" suffix are identical to the MLX
runs. Decoding: temperature 0 (greedy), seed 0, num_ctx 8192 (longest HealthBench prompt + app prompt: ~3,700 tokens).
Requests are sent one at a time, with retries and backoff (the PC's GPU is shared with video rendering)."""
import json
import os
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
# OLLAMA_URL: on the PC itself http://127.0.0.1:11434 (default); from the Mac, the PC's Tailscale address.
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
# CLAUDE_BIN: the Claude Code CLI (graders, AgentClinic moderator); on the PC %USERPROFILE%\.local\bin\claude.exe.
CLAUDE_BIN = os.environ.get("CLAUDE_BIN", "claude")
TAGS = {"mlx-community/Qwen3-4B-Instruct-2507-4bit": "qwen3:4b-instruct-2507-q4_K_M",
        "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit": "qwen3:30b-a3b-instruct-2507-q4_K_M",
        # candidate for the app (user's request 30/11): hybrid reasoning model, run with enable_thinking=False as the app does
        "mlx-community/Qwen3.6-35B-A3B-4bit": "qwen3.6:35b-a3b",
        "mlx-community/medgemma-27b-text-it-4bit": "hf.co/unsloth/medgemma-27b-text-it-GGUF:Q4_K_M",
        "mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit": "mistral-small3.2:24b"}
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 8192}


class _JinjaTemplate:
    """The model's own chat_template.jinja rendered like transformers does (sandboxed Jinja, trim/lstrip blocks), for
    tokenizers the venv's older transformers cannot load (Qwen3.6). Only apply_chat_template(tokenize=False) is used."""

    def __init__(self, path):
        import os
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def raise_exception(msg):
            raise ValueError(msg)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = raise_exception
        env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False: json.dumps(x, indent=indent,
                                                                                      ensure_ascii=ensure_ascii)
        f = os.path.join(path, "chat_template.jinja")
        src = open(f).read() if os.path.exists(f) else json.load(open(os.path.join(path, "tokenizer_config.json")))["chat_template"]
        self.template = env.from_string(src)

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, **kw):
        assert not tokenize
        return self.template.render(messages=messages, add_generation_prompt=add_generation_prompt, **kw)


def tokenizer(repo):
    """The model's tokenizer/chat-template files: tokenizers/<repo name>/ next to this script (copied there for the
    PC), else the local Hugging Face cache."""
    path = os.path.join(HERE, "tokenizers", repo.split("/")[-1])
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download
        path = snapshot_download(repo, local_files_only=True)
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path)
    except ValueError:
        return _JinjaTemplate(path)


class GenerationAborted(RuntimeError):
    """Ollama stopped a generation for the model's own behaviour ("token repeat limit reached": a greedy loop);
    deterministic at temperature 0, so it is not retried (01/12/2026)."""


def _post(path, body, timeout=1800, base=None, retry=True):
    """base: another Ollama server (default OLLAMA_URL); retry=False raises at once (the caller falls back)."""
    delays = [15, 60, 180, 600, 1200] if retry else []
    for attempt in range(len(delays) + 1):
        try:
            req = urllib.request.Request((base or OLLAMA) + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")
            if "repeat limit" in msg:
                raise GenerationAborted(msg[:300]) from e
            if "error parsing tool call" in msg and path == "/api/chat":
                # 01/12/2026: gpt-oss sometimes writes its answer in the harmony tool-call channel; Ollama then fails
                # to parse it as a tool call and returns 500 with the text in raw='...'. Deterministic (greedy): the
                # text is the model's reply, so it is kept as the answer instead of retrying.
                import re as _re
                m = _re.search(r"raw='(.*)', err=", msg, _re.S)
                if m and m.group(1).strip():
                    print(f"  [ollama] tool-call channel reply recovered ({len(m.group(1))} chars)", flush=True)
                    return {"message": {"content": m.group(1).strip(), "thinking": ""}, "done_reason": "stop",
                            "recovered": "tool-call parse error"}
            msg = msg[:300]
            if attempt == len(delays):
                raise
            print(f"  [ollama] {path} failed (HTTP {e.code} {msg[:120]}); retry in {delays[attempt]} s", flush=True)
            time.sleep(delays[attempt])
        except Exception as e:   # noqa: BLE001 - PC asleep, Tailscale down, GPU busy: back off
            if attempt == len(delays):
                raise
            print(f"  [ollama] {path} failed ({str(e)[:120]}); retry in {delays[attempt]} s", flush=True)
            time.sleep(delays[attempt])


def strip_bos(prompt):
    """A rendered template's leading BOS text ("<s>", "<bos>"): Ollama adds the model's BOS itself in raw mode."""
    for b in ("<s>", "<bos>"):
        if prompt.startswith(b):
            return prompt[len(b):]
    return prompt


def generate(repo, raw_prompt, max_tokens):
    """Greedy completion of a raw (already templated) prompt. Returns (text, prompt_tokens, gen_tokens, finish, tps)."""
    d = _post("/api/generate", {"model": TAGS[repo], "raw": True, "stream": False, "prompt": strip_bos(raw_prompt),
                                "keep_alive": "30m", "options": {**OPTIONS, "num_predict": max_tokens}})
    ev = d.get("eval_count", 0)
    tps = ev / (d["eval_duration"] / 1e9) if d.get("eval_duration") else 0.0
    finish = "length" if d.get("done_reason") == "length" else "stop"
    return d.get("response", ""), d.get("prompt_eval_count", 0), ev, finish, tps


def next_token_logprobs(repo, raw_prompt, top=20):
    """{token text: logprob} for the top next tokens of a raw prompt."""
    d = _post("/api/generate", {"model": TAGS[repo], "raw": True, "stream": False, "prompt": strip_bos(raw_prompt),
                                "keep_alive": "30m", "logprobs": True, "top_logprobs": top,
                                "options": {**OPTIONS, "num_predict": 1}})
    lp = d.get("logprobs") or []
    return {t["token"]: t["logprob"] for t in (lp[0]["top_logprobs"] if lp else [])}


def chat(tag, messages, think=None, max_tokens=1024, num_ctx=8192, base=None, retry=True):
    """Ollama's own chat endpoint (the model's built-in template), for models outside the app's Qwen family
    (gpt-oss-20b: harmony format, reasoning level via think="low"|"medium"|"high"). Returns
    (final text, thinking text, prompt_tokens, gen_tokens (thinking included), finish, tok/s).
    "cloud:*" tags (Fable 5.2, Astra 6.2) go to cloud_backend.py (01/12)."""
    if tag.startswith("cloud:"):
        import cloud_backend
        return cloud_backend.chat(tag, messages, max_tokens=max_tokens)
    body = {"model": tag, "messages": messages, "stream": False, "keep_alive": "30m",
            "options": {**OPTIONS, "num_ctx": num_ctx, "num_predict": max_tokens}}
    if think is not None:
        body["think"] = think
    d = _post("/api/chat", body, timeout=7200 if retry else 600, base=base, retry=retry)
    ev = d.get("eval_count", 0)
    tps = ev / (d["eval_duration"] / 1e9) if d.get("eval_duration") else 0.0
    m = d.get("message", {})
    finish = "length" if d.get("done_reason") == "length" else "stop"
    return m.get("content", ""), m.get("thinking", ""), d.get("prompt_eval_count", 0), ev, finish, tps
