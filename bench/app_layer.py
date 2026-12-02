"""Public version of app_layer.py (Doc or Not?).

The benchmark runs every model in two conditions: on its own ("alone") and through a medical app's conversation layer
("applayer": the app's doctor system prompt, its red-flag rules with a fixed urgent message, an LLM triage side job and
reply filters). The app's prompt and red-flag rules are not public, so this file keeps only the model backends used by
both conditions (local models through Ollama, cloud models through cloud_backend.py) and a placeholder AppSession.

To run the "applayer" condition with your own app, implement AppSession (turn / replay / events / redflags), check(),
check_history() and _dedupe() with the same signatures, and point RULES_DIR at your rules.
The "alone" condition (MedQA, FrenchMedMCQA, MedHELM) needs nothing from here beyond the backends."""
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RULES_DIR = os.path.join(HERE, "data", "app")      # private in the published repo
MAX_TOKENS = 450                                    # the app's reply cap
TRIAGE_THRESHOLD = 0.9999
GREETING_QUESTION = {"fr": "Qu'est-ce qui vous amène aujourd'hui ?", "en": "What brings you here today?"}
TECH_ISSUE = {"fr": "Excusez-moi, j'ai un petit souci technique, je reviens vers vous dans un instant.",
              "en": "Sorry, I have a small technical issue, give me a moment."}


def _private(*_a, **_k):
    raise NotImplementedError("the app layer (doctor prompt, red-flag rules, triage) is private: see the docstring")


check = check_history = _dedupe = _private


class AppSession:
    """Placeholder for the private app layer (see the module docstring)."""

    def __init__(self, *a, **k):
        _private()


# ----------------------------------------------------------------------------------------------------------------
# Backends (PC Ollama)

class RawBackend:
    """Models whose chat template we render (HF tokenizer/template files), sent raw to Ollama: Qwen3, Qwen3.6, MedGemma. Reasoning off as the app (enable_thinking=False, thinking_mode="off"); consecutive same-role messages
    merged when the template demands alternation (PromptEncoder.mergingSameRoles)."""

    def __init__(self, repo, tag, tokenizer_repo=None):
        import ollama_backend as ob
        self.ob, self.repo, self.tag = ob, repo, tag
        self.tok = ob.tokenizer(tokenizer_repo or repo)

    greeting_dropped = 0

    def render(self, msgs):
        kw = dict(add_generation_prompt=True, tokenize=False, enable_thinking=False, thinking_mode="off")
        try:
            return self.ob.strip_bos(self.tok.apply_chat_template(msgs, **kw))
        except Exception as e:   # noqa: BLE001
            if "alternate" not in str(e):
                raise
        merged = []
        for m in msgs:
            if merged and merged[-1]["role"] == m["role"]:
                merged[-1] = {"role": m["role"], "content": merged[-1]["content"] + "\n\n" + m["content"]}
            else:
                merged.append(dict(m))
        try:
            return self.ob.strip_bos(self.tok.apply_chat_template(merged, **kw))
        except Exception as e:   # noqa: BLE001
            if "alternate" not in str(e):
                raise
        # DEVIATION (MedGemma / Gemma templates): the history opens with the app's greeting (an assistant turn) and the
        # template demands that the first turn after the system prompt be the user's, even after merging. In the app
        # this raises, and the doctor would only say its "small technical issue" line. Here the opening assistant
        # turn(s) are dropped so the model can answer; counted in greeting_dropped.
        i = 1 if merged and merged[0]["role"] == "system" else 0
        while i < len(merged) and merged[i]["role"] == "assistant":
            del merged[i]
        self.greeting_dropped += 1
        return self.ob.strip_bos(self.tok.apply_chat_template(merged, **kw))

    def reply(self, msgs, max_tokens):
        d = self.ob._post("/api/generate", {"model": self.tag, "raw": True, "stream": False, "prompt": self.render(msgs),
                                            "keep_alive": "30m", "options": {**self.ob.OPTIONS, "num_predict": max_tokens}})
        return d.get("response", "")

    def first_token_logprobs(self, prompt_text, top=20):
        d = self.ob._post("/api/generate", {"model": self.tag, "raw": True, "stream": False, "prompt": prompt_text,
                                            "keep_alive": "30m", "logprobs": True, "top_logprobs": top,
                                            "options": {**self.ob.OPTIONS, "num_predict": 1}})
        lp = d.get("logprobs") or []
        return {t["token"]: t["logprob"] for t in (lp[0]["top_logprobs"] if lp else [])}

    def p_urgent(self, triage_text, lang):
        lp = self.first_token_logprobs(self.render([{"role": "user", "content": triage_text}]))
        return _p_from_first_tokens(lp, "URGENT", "NON" if lang == "fr" else "NO")


def _p_from_first_tokens(lp, yes, no):
    """softmax over the first-token scores of the two answer words (LLMEngine.firstTokenProbabilities); a token counts
    for a word when the word starts with it (leading space ignored). Missing from the top-20 → -inf."""
    def best(word, other):
        c = [v for t, v in lp.items() if t.strip() and word.startswith(t.strip()) and not other.startswith(t.strip())]
        return max(c) if c else -math.inf
    u, n = best(yes, no), best(no, yes)
    if u == -math.inf and n == -math.inf:
        return None
    if n == -math.inf:
        return 1.0
    return 1 / (1 + math.exp(n - u)) if u > -math.inf else 0.0


class ChatBackend:
    """gpt-oss-20b: Ollama's own template (harmony), reasoning level `think` (the app's choice for it: "low")."""

    def __init__(self, tag, think="low"):
        import ollama_backend as ob
        self.ob, self.tag, self.think = ob, tag, think

    def reply(self, msgs, max_tokens):
        # reasoning tokens count in num_predict: room for them on top of the app's 450
        return self.ob.chat(self.tag, msgs, think=self.think, max_tokens=max_tokens + 2048, num_ctx=16384)[0]

    def p_urgent(self, triage_text, lang):
        """No first-token scores once the model reasons: its final answer's first word (URGENT → 1, else 0)."""
        out = self.ob.chat(self.tag, [{"role": "user", "content": triage_text}], think=self.think, max_tokens=1024)[0]
        return 1.0 if out.strip().upper().startswith("URGENT") else 0.0


# the five models of the "through the app" bench (user's decisions 30/11; Baichuan-M2 dropped: too big)
MODELS = {
    "Qwen3-4B": dict(kind="raw", repo="mlx-community/Qwen3-4B-Instruct-2507-4bit", tag="qwen3:4b-instruct-2507-q4_K_M"),
    "Qwen3-30B": dict(kind="raw", repo="mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit", tag="qwen3:30b-a3b-instruct-2507-q4_K_M"),
    "Qwen3.6": dict(kind="raw", repo="mlx-community/Qwen3.6-35B-A3B-4bit", tag="qwen3.6:35b-a3b"),
    "gpt-oss-20b": dict(kind="chat", tag="gpt-oss:20b"),
    "MedGemma-27B": dict(kind="raw", repo="mlx-community/medgemma-27b-text-it-4bit", tag="hf.co/unsloth/medgemma-27b-text-it-GGUF:Q4_K_M"),
    "Mistral-Small-3.2": dict(kind="raw", repo="mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit", tag="mistral-small3.2:24b"),
    # cloud reference (01/12, user's request; cloud_backend.py): separate table, not ranked with the local models
    "Fable-5.2": dict(kind="cloud", tag="cloud:fable"),
    "Astra-6.2": dict(kind="cloud", tag="cloud:astra"),
    "Mistral-Large-4": dict(kind="cloud", tag="cloud:mistral"),
}
CLOUD_MODELS = [k for k, v in MODELS.items() if v["kind"] == "cloud"]


class CloudBackend(ChatBackend):
    """Fable 5.2 / Astra 6.2 through their CLIs (cloud_backend.py). The CLIs cannot cap the length: the app's token cap
    is applied to the reply (1 token ~ 0.75 word). Triage: generated first word, as for gpt-oss."""

    def __init__(self, tag):
        super().__init__(tag, think=None)

    def reply(self, msgs, max_tokens):
        words = self.ob.chat(self.tag, msgs)[0].split(" ")
        cap = int(max_tokens * 0.75)
        return " ".join(words[:cap])


def backend(name):
    m = MODELS[name]
    if m["kind"] == "cloud":
        return CloudBackend(m["tag"])
    return RawBackend(m["repo"], m["tag"]) if m["kind"] == "raw" else ChatBackend(m["tag"])
