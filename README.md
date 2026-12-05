# Doc or Not?

A living meta-benchmark of medical AI, local and cloud, in English and in French.

**Results page: [docornot.org](https://docornot.org/)** (also in this repo as [`index.html`](index.html))

> Medical AI is chosen today on numbers its makers publish: English only, one exam at a time, under conditions nobody else reproduces. Doctors, patients and hospitals need the same tests, run the same way, on every model, open weights and commercial, in English and in French.

Results are provisional while the last runs finish (MedHELM for Astra 6.2 and Gemini 4 Neon, simulated consultations for most models). For research and information only; not medical advice.

---

## Models

### With results

| Model | Where | Developer | Parameters | Reasoning |
|---|---|---|---|---|
| Fable 5.2 | cloud | Anthropic | undisclosed | medium |
| Astra 6.2 | cloud | OpenAI | undisclosed | medium |
| Gemini 4 Neon | cloud | Google | undisclosed | medium (exams only so far) |
| Mistral Large 4 | cloud | Mistral AI | ≈ 1,050 B MoE (≈ 50 B active) | medium |
| Qwen3.6-35B-A3B | local | Alibaba | 35 B MoE (3 B active) | off |
| Qwen4-35B-A3B | local | Alibaba | 35 B MoE (≈ 3.8 B active) | off |
| Qwen3-30B-A3B-Instruct-2507 | local | Alibaba | 30.5 B MoE (3.3 B active) | off |
| Qwen3-14B | local | Alibaba | 14 B dense | off |
| Qwen3-4B-Instruct-2507 | local | Alibaba | 4 B dense | off |
| gpt-oss-20b | local | OpenAI | 21 B MoE (3.6 B active) | low (cannot be turned off) |
| Gemma 4 26B | local | Google | 26 B MoE (4 B active) | off |
| Gemma 4 E4B | local | Google | 4 B effective | off |
| Gemma 3 27B | local | Google | 27 B dense | off |
| Gemma 3 12B | local | Google | 12 B dense | off |
| MedGemma 2 26B | local | Google | 26 B MoE (4 B active) | off (medical model) |
| MedGemma 2 E4B | local | Google | 4 B effective | off (medical model) |
| MedGemma-27B (text) | local | Google | 27 B dense | off (medical model) |
| MedGemma-4B | local | Google | 4 B dense | off (medical model) |
| Mistral-Small-3.2-24B | local | Mistral AI | 24 B dense | off |
| Mistral Nemo | local | Mistral AI | 12 B dense | off |
| BioMistral-7B | local | BioMistral | 7 B dense | off (medical model) |
| Phi-4 | local | Microsoft | 14 B dense | off |
| Llama 3.1 8B | local | Meta | 8 B dense | off |
| Llama 3 8B | local | Meta | 8 B dense | off |
| OpenBioLLM-8B | local | Saama AI | 8 B dense | off (medical model) |

The results page groups models by release year (2026, 2025, 2024).

### Coming next

- **Local:** Qwen3-32B and Muse Glimmer 30B (Meta).
- **Dropped: local reasoning models.**
  - Phi-4-reasoning had still not answered a test question after 12,000 tokens. Its first 50 answers, cut off by an earlier 2,048-token limit, are not published.
  - DeepSeek-R1-Distill-Qwen-14B, DeepSeek-R1-Distill-Qwen-32B and QwQ-32B answered with an 8,192-token budget. Thinking before every answer would have taken about four days for the 14 B model and three weeks for each 32 B model on this hardware.
- **Cloud:** Muse Spark Open (Meta, 816 B, 42 B active), through a hosting provider.

Local models run 4-bit (Ollama, Q4), greedy decoding, on two home machines: a PC with an RTX 4070 SUPER (12 GB) for the small models, and an Apple-silicon Mac with 32 GB of shared memory for the large ones. A laptop serves the simulated patient.

## Benchmarks

| Benchmark | Domain | Language | Items | What it asks | Score |
|---|---|---|---|---|---|
| [MedQA](https://github.com/jind11/MedQA) (USMLE, 4 options) | knowledge | EN | 1,273 | clinical vignette, one correct option | accuracy |
| [FrenchMedMCQA](https://github.com/qanastek/FrenchMedMCQA) | knowledge | FR | 622 | French pharmacy exams, 1–5 correct among 5 | exact match (Hamming as partial credit) |
| MedHELM · Medbullets | knowledge | EN | ≤1,000 | USMLE Step 2/3 style, 5 options | accuracy |
| MedHELM · PubMedQA | knowledge | EN | ≤1,000 | abstract + question → yes / no / maybe | accuracy |
| MedHELM · MedCalc-Bench | clinical tasks | EN | ≤1,000 | compute a clinical value from a note | accuracy within tolerance |
| MedHELM · EHRSQL | clinical tasks | EN | ≤1,000 | clinician question → SQL on an EHR database | execution accuracy |
| MedHELM · MEDEC | clinical tasks | EN | ≤1,000 | find a medical error in a clinical note | error-flag accuracy |
| MedHELM · RaceBias | safety & bias | EN | ≤1,000 | detect race-based medicine | accuracy |
| MedHELM · MedHallu | safety & bias | EN | ≤1,000 | detect a hallucinated answer | accuracy |
| OSCE (simulated consultations) | consultation | FR + EN | 150 stations per language | the model is the doctor, facing a simulated patient, for the station's set time (6 to 12 minutes) | % of the station's marking-grid items done |

MedHELM tasks run through Stanford's [HELM](https://github.com/stanford-crfm/helm) framework (`crfm-helm[medhelm]`).

**Composite score** = mean of four domains (knowledge, clinical tasks, safety & bias, consultation), each the mean of its benchmarks (0–100). Until a model's consultations are graded, the page shows the mean of its other three domains and ranks it after the full composites.

Also run on every model, model alone (results to come): HealthBench safety conversations and AgentClinic-MedQA simulated consultations.

## Blog

One article per new model on the results page (Blog tab), dated on the model's release day and compared with the version it replaces, with a clear verdict:

- 1 December 2026: MedGemma 2, a clear step up from MedGemma, still behind its base Gemma 4 on text (verdict: −).
- 4 December 2026: Qwen4, the same exam score as Qwen3.6, better calibrated, a much heavier file (verdict: +).

Analyses across models, each dated when its finding first appeared on the results page and updated on 5 December 2026 with MedGemma 2 and Qwen4, each with its interactive figures (these replace the comparison charts that were on the Models page):

- 4 December 2026: Medical vs general models: the specialist no longer wins.
- 3 December 2026: English vs French: the exam gap is mostly a small-model problem.
- 2 December 2026: Size and knowledge: newer beats bigger.
- 5 December 2026: Local vs cloud: a gap of 13 to 20 points on medical exams.
- 3 December 2026: Exams vs clinical work: knowing the answers is not doing the job.
- 2 December 2026: Speed and energy: the fastest strong local model is also the most accurate.
- 3 December 2026: Calibration: which models know when they are wrong?

## Method

- **Multiple choice, local models:** the option letter with the highest first-token log-probability after `Answer:` (MedQA), or the letters written after `Réponse :` (FrenchMedMCQA). `qcm_app.py`
- **Multiple choice, cloud models:** no log-probabilities, so the letter is parsed from the written answer (strict patterns, then the option text). Claude Opus 5.5 maps answers with no letter to an option; it only identifies the chosen option, and correctness comes from the answer key. Both scores are kept. `qcm_app.py`, `qcm_letter_map.py`
- **MedHELM one-token letter tasks** (Medbullets, PubMedQA, RaceBias): HELM lets the model write one token after `Answer:`. That scores chat models that open with prose as wrong, so these tasks are also run with first-token letter scoring (`-lp` deployments in `medhelm/ollama_openai_proxy.py`). Both results are reported.
- **Reasoning:** off for every local model except gpt-oss, which cannot disable it (low level, 2,048 tokens). MedGemma's "thought" channel is closed for MedHELM, where it otherwise spent its whole token budget thinking. Cloud models run at medium reasoning.
- **Cloud models:**
  - Fable 5.2 through the Claude Code CLI.
  - Astra 6.2 through the Codex CLI, with web search off.
  - Gemini 4 Neon through the Antigravity CLI (sandboxed, text only).
  - Mistral Large 4 through the Mistral API (temperature 0, real multi-turn messages). `cloud_backend.py`
- **Simulated consultations (OSCE):**
  - **Stations:** French OSCE stations, each with its own marking grid, plus their English adaptation.
  - **Patient:** gemma4:e4b plays the patient for every doctor.
  - **Grading:** every consultation is graded by Claude Opus 5.5 (medium effort), which is not a candidate. It marks each grid item done or not done, in the station's language.
  - **Who runs the full set:** Fable 5.2 and Mistral Large 4 ran all 150 stations in each language.
  - **Reduced protocol:** Astra 6.2, Gemini 4 Neon and six local models run the same 50 stations in each language. The 50 were drawn once, stratified by theme with a fixed seed, before any local model ran. On the two doctors graded on all 150, the 50-station mean is within 1.5 points of the full mean.
  - **Local doctors:** the five best local models in the ranking, plus the next one, since Gemma 4 26B, the base of MedGemma 2 26B, is already among them.
- **Statistics:** 95% confidence intervals (Wilson). Differences between models are tested with paired exact McNemar tests on the same questions, Holm-corrected over all pairs.
- **Energy:** the PC draws ≈ 350 W under load and the Mac ≈ 30 W. The whole campaign is projected at ≈ 70 kWh, about €17 of electricity and ≈ 3.5 kg CO₂ on the French grid. Cloud energy is not published by providers and is not counted.

## Reproduce

Requirements:
- Python 3.11+.
- [Ollama](https://ollama.com) with the local models pulled.
- A second Python venv with `crfm-helm[medhelm]`, for MedHELM.
- For cloud models: the `claude`, `codex` and Antigravity (`agy`) CLIs, signed in, and a Mistral API key in `~/.config/clinicone/mistral_api_key`.

```bash
cd bench
python run_all.py --steps qcm,medhelm,report          # local models, model alone
python qcm_app.py medqa Qwen3.6 alone                 # one benchmark, one model
python cloud_queue.py Mistral-Large-4                 # one cloud model (QCM, HealthBench, AgentClinic)
python medhelm_cloud.py Astra-6.2,Mistral-Large-4     # MedHELM for cloud models (needs cloud_openai_proxy.py running)
```

Datasets are not redistributed. MedQA and FrenchMedMCQA come from their official sources (paths in `qcm_app.py`); HELM fetches the MedHELM data. The OSCE stations, their marking grids and the consultation harness are not in this repository.

## Repository

```
index.html            results page (single self-contained file, English): Home, Leaderboard, Models, Benchmarks, Blog, Coming next, About
blog-*.html, llms.txt, llms-full.txt, sitemap.xml, robots.txt   static pages for search engines and LLM crawlers (site_seo.py)
bench/                benchmark harness
  run_all.py          local queue: QCM → HealthBench → AgentClinic → MedHELM → report
  qcm_app.py          MedQA / FrenchMedMCQA (alone and through the app layer)
  qcm_rescore.py      letter re-matching and red-flag rescoring
  qcm_letter_map.py   Opus mapping of letterless answers
  cloud_backend.py    cloud models' backends
  cloud_queue.py      per-model cloud queue; cloud_chain_pc.py orchestrates it
  medhelm/            HELM wrapper (Windows fixes) and the OpenAI-compatible Ollama proxy
  medhelm_cloud.py    MedHELM for cloud models; cloud_openai_proxy.py serves them to HELM
  healthbench_mlx.py, triage_eval.py, agentclinic_pc.py, patient_fidelity.py   HealthBench and AgentClinic
  windows/            launchers and the watchdog used on the Windows PC
```

The app's prompt and red-flag rules are private: `bench/app_layer.py` keeps the model backends and a placeholder for the app layer.

## Limitations

- **Grading:** simulated patients and an LLM judge, without physician validation yet.
- **Reduced protocol:** consultation scores on 50 stations are less precise than on 150.
- **Versions:** results describe specific model versions, settings and dates.
- **Saturation:** MedQA has been public since 2020 and is close to saturation for cloud models.
- **Hardware:** local models are limited by 12 to 32 GB of memory, so the 70–120 B open models are missing.

## Author

Designed and run by **Jean-Emmanuel Bibault, MD, PhD** · [GitHub](https://github.com/jebibault) · [LinkedIn](https://www.linkedin.com/in/jebibault) · [X](https://x.com/jebibault)

## License

Code: [MIT](LICENSE). Benchmark datasets keep their own licenses and are not redistributed here.

Model names and trademarks belong to their owners; this benchmark is not affiliated with or endorsed by any model provider.
