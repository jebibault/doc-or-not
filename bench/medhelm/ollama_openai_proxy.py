"""Minimal OpenAI-compatible chat endpoint (127.0.0.1:11500) for MedHELM, model alone (30/11/2026).
HELM's VLLMChatClient sends /v1/chat/completions here. For the models whose chat template we render (Qwen3, Qwen3.6,
MedGemma, Mistral; reasoning off as the app), the messages are rendered with the model's own template
(tokenizers/<model>/) and sent RAW to Ollama, as in the other benchmarks; gpt-oss-20b goes through Ollama's chat with
think="low". Greedy unless HELM asks for another temperature; one request at a time on the PC.
Run: <python> medhelm/ollama_openai_proxy.py   (OLLAMA_URL as for ollama_backend.py)"""
import json
import math
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import app_layer as A   # noqa: E402
import ollama_backend as ob   # noqa: E402

PORT = 11500
# HELM model slug -> app_layer.MODELS name
SLUGS = {"qwen3-4b-instruct-2507": "Qwen3-4B", "qwen3-30b-a3b-instruct-2507": "Qwen3-30B",
         "qwen3.6-35b-a3b": "Qwen3.6", "gpt-oss-20b": "gpt-oss-20b", "medgemma-27b-text-it": "MedGemma-27B",
         "mistral-small-3.2-24b-instruct-2506": "Mistral-Small-3.2"}
_b, _lock, _one = {}, threading.Lock(), threading.Lock()
# 02/12/2026: MedGemma "thinks aloud" (Gemma thought channel) when there is no system prompt, which is MedHELM's case:
# it spent HELM's whole token budget (256 on medec) thinking and returned no answer. Every model runs with reasoning
# off (as in the app; MedGemma did not think through the app layer's system prompt), so its model turn opens with an
# empty thought block, which makes it answer directly.
NO_THOUGHT = {"MedGemma-27B": "<unused94>\n<unused95>"}
LETTERS = re.compile(r"^([A-J])\. ", re.M)


def backend(name):
    with _lock:
        if name not in _b:
            _b[name] = A.backend(name)
        return _b[name]


def content_text(c):
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        msgs = [{"role": m["role"], "content": content_text(m.get("content"))} for m in body["messages"]]
        lp = body["model"].endswith("-lp")   # 02/12: first-token letter scoring variant (see below)
        b = backend(SLUGS[body["model"][:-3] if lp else body["model"]])
        max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or 1024
        with _one:
            if isinstance(b, A.ChatBackend):
                text = ob.chat(b.tag, msgs, think=b.think, max_tokens=max_tokens + 2048, num_ctx=16384)[0]
                finish, pt, ct = "stop", 0, 0
            elif lp and max_tokens <= 1 and LETTERS.findall(msgs[-1]["content"]):
                # 02/12/2026: HELM's multiple-choice adapter lets the model write ONE token after "Answer:"; chat
                # models that open with prose ("Based", "To") or a blank token (MedGemma) are then scored wrong
                # whatever they know. The "-lp" deployments answer with the option letter whose first-token score is
                # highest (the method of our MedQA runs, qcm_app.py); reported next to HELM's own generation.
                letters = sorted(set(LETTERS.findall(msgs[-1]["content"])))
                lps = b.first_token_logprobs(b.render(msgs) + "Answer:")   # as qcm_app.py (MedQA)
                score = {x: max(lps.get(x, -math.inf), lps.get(" " + x, -math.inf)) for x in letters}
                best = max(letters, key=lambda x: score[x])
                text = best if score[best] > -math.inf else ""
                finish, pt, ct = "stop", 0, 1
            else:
                opts = {**ob.OPTIONS, "num_predict": max_tokens, "temperature": body.get("temperature", 0) or 0}
                stop = body.get("stop")
                if stop:
                    opts["stop"] = [stop] if isinstance(stop, str) else stop
                d = ob._post("/api/generate", {"model": b.tag, "raw": True, "stream": False, "prompt": b.render(msgs) + NO_THOUGHT.get(SLUGS[body["model"].removesuffix("-lp")], ""),
                                               "keep_alive": "30m", "options": opts})
                text = d.get("response", "")
                finish = "length" if d.get("done_reason") == "length" else "stop"
                pt, ct = d.get("prompt_eval_count", 0), d.get("eval_count", 0)
        out = {"id": f"chatcmpl-{time.time_ns()}", "object": "chat.completion", "created": int(time.time()),
               "model": body["model"],
               "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
               "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}}
        raw = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
