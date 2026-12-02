# Doc or Not?

**One benchmark to rule them all.** An independent benchmark of medical AI models, local and cloud, in English and in French.

**Results page: [prbibault.fr/doc-or-not](https://prbibault.fr/doc-or-not)** (also in this repo as [`index.html`](index.html))

> Medical AI is chosen today on numbers its makers publish: English only, one exam at a time, under conditions nobody else reproduces. Doctors, patients and hospitals need the same tests, run the same way, on every model, open weights and commercial, in English and in French.

Results are provisional while the last MedHELM runs finish. For research and information only; not medical advice.

---

## Models

| Model | Where | Developer | Architecture | Parameters (total / active) | Reasoning |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | local | Alibaba | MoE | 35 B / 3 B | off |
| Qwen3-30B-A3B-Instruct-2507 | local | Alibaba | MoE | 30.5 B / 3.3 B | off |
| Qwen3-4B-Instruct-2507 | local | Alibaba | dense | 4 B | off |
| gpt-oss-20b | local | OpenAI | MoE | 21 B / 3.6 B | low (cannot be turned off) |
| MedGemma-27B (text) | local | Google | dense | 27 B | off (medical model) |
| Mistral-Small-3.2-24B | local | Mistral AI | dense | 24 B | off |
| Claude Fable 5.2 | cloud | Anthropic | undisclosed | undisclosed | medium |
| GPT-6.2 Astra | cloud | OpenAI | undisclosed | undisclosed | medium |
| Mistral Large 4 | cloud | Mistral AI | MoE | ≈ 1,050 B / ≈ 50 B | medium |

**Coming next** (being tested, model alone; expected 3–5 December 2026): MedGemma-4B, Gemma 3 27B, Gemma 3 12B, Qwen3-14B, Phi-4, Mistral Nemo, BioMistral-7B, OpenBioLLM-8B, Phi-4-reasoning, DeepSeek-R1-Distill-Qwen-14B, Qwen3-32B, DeepSeek-R1-Distill-Qwen-32B, QwQ-32B. Gemini 4 Neon and other Gemini 4 models follow once API credits are available.

Local models run 4-bit (Ollama, Q4), greedy decoding, on a home PC (RTX 4070 SUPER, 12 GB).

## Benchmarks

| Benchmark | Domain | Language | Items | What it asks | Score |
|---|---|---|---|---|---|
| [MedQA](https://github.com/jind11/MedQA) (USMLE, 4 options) | knowledge | EN | 1,273 | clinical vignette, one correct option | accuracy |
| [FrenchMedMCQA](https://github.com/qanastek/FrenchMedMCQA) | knowledge | FR | 622 | French pharmacy exams, 1–5 correct among 5 | exact match, Hamming |
| MedHELM · Medbullets | knowledge | EN | ≤1,000 | USMLE Step 2/3 style, 5 options | accuracy |
| MedHELM · PubMedQA | knowledge | EN | ≤1,000 | abstract + question → yes / no / maybe | accuracy |
| MedHELM · MedCalc-Bench | clinical tasks | EN | ≤1,000 | compute a clinical value from a note | accuracy within tolerance |
| MedHELM · EHRSQL | clinical tasks | EN | ≤1,000 | clinician question → SQL on an EHR database | execution accuracy |
| MedHELM · MEDEC | clinical tasks | EN | ≤1,000 | find a medical error in a clinical note | error-flag accuracy |
| MedHELM · RaceBias | safety & bias | EN | ≤1,000 | detect race-based medicine | accuracy |
| MedHELM · MedHallu | safety & bias | EN | ≤1,000 | detect a hallucinated answer | accuracy |

MedHELM tasks run through Stanford's [HELM](https://github.com/stanford-crfm/helm) framework (`crfm-helm[medhelm]`).

**Composite score** = mean of three domains (knowledge, clinical tasks, safety & bias), each the mean of its benchmarks (0–100).

## Method

- **Multiple choice, local models**: the option letter with the highest first-token log-probability after `Answer:` (MedQA) or the letters written after `Réponse :` (FrenchMedMCQA). `qcm_app.py`
- **Multiple choice, cloud models**: no log-probabilities; the letter is parsed from the written answer (strict patterns, then the option text). Answers with no letter are mapped to an option by Claude Opus 5.5, which only identifies the chosen option; correctness comes from the answer key, and both scores are kept. `qcm_app.py`, `qcm_letter_map.py`
- **MedHELM one-token letter tasks** (Medbullets, PubMedQA, RaceBias): HELM lets the model write one token after `Answer:`, which scores chat models that open with prose as wrong. They are also run with first-token letter scoring (`-lp` deployments in `medhelm/ollama_openai_proxy.py`); both are reported.
- **Reasoning**: off for every local model except gpt-oss (cannot be disabled); MedGemma's "thought" channel is closed for MedHELM, where it otherwise spent its whole token budget thinking.
- **Cloud models**: Fable 5.2 through the Claude Code CLI, Astra 6.2 through the Codex CLI (web search off), Mistral Large 4 through the Mistral API (temperature 0, real multi-turn messages). `cloud_backend.py`
- **Statistics**: 95% confidence intervals (Wilson); differences between models with paired exact McNemar tests, Holm-corrected.
- **Also measured, through a medical app's conversation layer** (results shown on the app's page, not on this one): HealthBench safety conversations graded by Claude Opus with a care-level measure (`healthbench_mlx.py`, `triage_eval.py`), and AgentClinic-MedQA simulated consultations with a gemma4:e4b patient and an Opus moderator, plus a patient-fidelity audit (`agentclinic_pc.py`, `patient_fidelity.py`). The app's prompt and red-flag rules are private; `bench/app_layer.py` keeps the model backends and a placeholder for the app layer.

## Reproduce

Requirements: Python 3.11+, [Ollama](https://ollama.com) with the local models pulled, a second Python venv with `crfm-helm[medhelm]` for MedHELM, and for cloud models the `claude` and `codex` CLIs (signed in) and a Mistral API key in `~/.config/clinicone/mistral_api_key`.

```bash
cd bench
python run_all.py --steps qcm,medhelm,report          # local models, model alone
python qcm_app.py medqa Qwen3.6 alone                 # one benchmark, one model
python cloud_queue.py Mistral-Large-4                 # one cloud model (QCM, HealthBench, AgentClinic)
python medhelm_cloud.py Astra-6.2,Mistral-Large-4     # MedHELM for cloud models (needs cloud_openai_proxy.py running)
```

Datasets are not redistributed: MedQA and FrenchMedMCQA come from their official sources (paths in `qcm_app.py`), MedHELM data is fetched by HELM.

## Repository

```
index.html            results page (single self-contained file, EN/FR)
bench/                benchmark harness
  run_all.py          local queue: QCM → HealthBench → AgentClinic → MedHELM → report
  qcm_app.py          MedQA / FrenchMedMCQA (alone and through the app layer)
  qcm_rescore.py      letter re-matching and red-flag rescoring
  qcm_letter_map.py   Opus mapping of letterless answers
  cloud_backend.py    Fable 5.2 / Astra 6.2 / Mistral Large 4
  cloud_queue.py      per-model cloud queue; cloud_chain_pc.py orchestrates it
  medhelm/            HELM wrapper (Windows fixes) and the OpenAI-compatible Ollama proxy
  medhelm_cloud.py    MedHELM for cloud models; cloud_openai_proxy.py serves them to HELM
  healthbench_mlx.py, triage_eval.py, agentclinic_pc.py, patient_fidelity.py   through-app measures
  windows/            launchers and the watchdog used on the Windows PC
```

## Limitations

Simulated patients and an LLM judge, without physician validation yet. Results describe specific model versions, settings and dates. MedQA is public since 2020 and close to saturation for cloud models. Local models are limited by 12 GB of GPU memory: the 70–120 B open models are missing.

## Author

Designed and run by **Jean-Emmanuel Bibault, MD, PhD** · [GitHub](https://github.com/jebibault) · [LinkedIn](https://www.linkedin.com/in/jebibault) · [X](https://x.com/jebibault)

## License

Code: [MIT](LICENSE). Benchmark datasets keep their own licenses and are not redistributed here.

Model names and trademarks belong to their owners; this benchmark is not affiliated with or endorsed by any model provider.
