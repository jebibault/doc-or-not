"""OpenAI-compatible chat endpoint on the Mac (Tailscale, port 11501) for MedHELM with the cloud reference models
(01/12/2026; user: « Oui, si le quota le permet »). The PC's HELM sends /v1/chat/completions here; the messages go to
cloud_backend.chat (Fable 5.2 via claude -p, Astra 6.2 via codex exec), model alone. The CLIs take no temperature,
stop sequence or token cap: the provider's sampling, and the reply cut to HELM's max_tokens (1 token ~ 0.75 word).
Run on the Mac: python3 cloud_openai_proxy.py"""
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cloud_backend

PORT = 11501
SLUGS = {"fable-5.2": "cloud:fable", "astra-6.2": "cloud:astra", "mistral-large-4": "cloud:mistral"}


def content_text(c):
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        raw = json.dumps({"data": [{"id": s, "object": "model"} for s in SLUGS]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        msgs = [{"role": m["role"], "content": content_text(m.get("content"))} for m in body["messages"]]
        text = cloud_backend.chat(SLUGS[body["model"]], msgs)[0]
        cap = body.get("max_completion_tokens") or body.get("max_tokens")
        finish = "stop"
        if cap:
            keep = max(1, int(cap * 0.75))   # HELM asks max_tokens=1 for letter answers: keep the first word
            words = text.split()
            if len(words) > keep:
                text, finish = " ".join(words[:keep]), "length"
        with open("cloud_proxy_requests.log", "a") as f:
            f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "model": body["model"], "max_tokens": cap,
                                "stop": body.get("stop"), "chars_in": sum(len(m["content"]) for m in msgs),
                                "out": text[:80], "finish": finish}) + "\n")
        out = {"id": f"chatcmpl-{time.time_ns()}", "object": "chat.completion", "created": int(time.time()),
               "model": body["model"],
               "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
               "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
        raw = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


if __name__ == "__main__":
    ThreadingHTTPServer((os.environ.get("PROXY_HOST", "0.0.0.0"), PORT), H).serve_forever()   # PC: 127.0.0.1
