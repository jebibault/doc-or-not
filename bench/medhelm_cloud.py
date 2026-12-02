"""MedHELM for the cloud reference models (01/12/2026, user: « Oui, si le quota le permet »), run on the PC after the
local runs: same 7 automatic benchmarks, suite and instance cap as run_all.py's MEDHELM step, model alone. HELM sends
the requests to the Mac's cloud_openai_proxy.py (Tailscale 100.89.132.8:11501), which calls Fable 5.2 / Astra 6.2
through their CLIs. Tokenizer for HELM's prompt-length bookkeeping: Qwen3's (a stand-in; the cloud tokenizers are not
public). Separate HELM config (medhelm/prod_env_cloud), same output folder; medhelm-summary.json is rebuilt with all runs.
Usage (PC venv python): python medhelm_cloud.py [Fable-5.2,Astra-6.2]   -> MEDHELM_CLOUD_DONE.txt when finished"""
import os
import sys
import time

import run_all as R

SLUG = {"Fable-5.2": "fable-5.2", "Astra-6.2": "astra-6.2", "Mistral-Large-4": "mistral-large-4"}
BASE = os.environ.get("CLOUD_PROXY", "http://100.89.132.8:11501/v1")
TOK = "Qwen3-4B-Instruct-2507-4bit"
# dry runs: MEDHELM_CLOUD_TEST=1 -> 2 instances of one entry, suite "clinicone-cloudtest", no summary rebuild
TEST = os.environ.get("MEDHELM_CLOUD_TEST") == "1"
R.LOG = os.path.join(R.HERE, "medhelm_cloud_test.log" if TEST else "medhelm_cloud.log")
if TEST:
    R.HELM_SUITE, R.HELM_ENTRIES = "clinicone-cloudtest", ["pubmed_qa:"]
MAX = "2" if TEST else "1000"


def write_env(models):
    pe = os.path.join(R.HERE, "medhelm", "prod_env_cloud")
    os.makedirs(pe, exist_ok=True)
    dep, meta, tok = ["model_deployments:"], ["models:"], ["tokenizer_configs:"]
    for m in models:
        s = SLUG[m]
        dep += [f"  - name: clinicone/{s}", f"    model_name: clinicone/{s}", f"    tokenizer_name: clinicone/{s}",
                "    max_sequence_length: 32768", "    client_spec:",
                '      class_name: "helm.clients.vllm_client.VLLMChatClient"', "      args:",
                f'        base_url: "{BASE}"', f"        vllm_model_name: {s}"]
        meta += [f"  - name: clinicone/{s}", f"    display_name: {m} (cloud reference)",
                 "    description: Cloud reference model for the Clinic One reference benchmarks.",
                 "    creator_organization_name: Clinic One", "    access: limited", "    release_date: 2026-01-01",
                 "    tags: [TEXT_MODEL_TAG, LIMITED_FUNCTIONALITY_TEXT_MODEL_TAG, INSTRUCTION_FOLLOWING_MODEL_TAG]"]
        path = os.path.join(R.HERE, "tokenizers", TOK).replace("\\", "/")
        tok += [f"  - name: clinicone/{s}", "    tokenizer_spec:",
                '      class_name: "helm.tokenizers.huggingface_tokenizer.HuggingFaceTokenizer"', "      args:",
                f'        pretrained_model_name_or_path: "{path}"', '    end_of_text_token: ""', '    prefix_token: ""']
    for name, lines in (("model_deployments.yaml", dep), ("model_metadata.yaml", meta), ("tokenizer_configs.yaml", tok)):
        with open(os.path.join(pe, name), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    models = (sys.argv[1] if len(sys.argv) > 1 else "Fable-5.2,Astra-6.2,Mistral-Large-4").split(",")
    R.log("MEDHELM CLOUD " + ", ".join(models))
    write_env(models)
    for m in models:
        for e in R.HELM_ENTRIES:
            if not R._helm_done(e, SLUG[m]):
                R.run([R.HELM_PY, "-u", "helm_run.py", "--run-entries", f"{e}model=clinicone/{SLUG[m]}",
                       "--suite", R.HELM_SUITE, "--max-eval-instances", MAX, "--local-path", "prod_env_cloud",
                       "-o", "benchmark_output"], cwd=os.path.join(R.HERE, "medhelm"))
    if TEST:
        sys.exit(0)
    R.medhelm_summary()
    open(os.path.join(R.HERE, "MEDHELM_CLOUD_DONE.txt"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
