# Research Plan — BLP-2027 Shared Task 2: Multilingual Cultural QA

*Drafted 2026-11-11. Sources: https://multilingual-qa.github.io, https://github.com/AridHasan/blp27_task2, https://blp-workshop.github.io*

---

## 1. The task in one paragraph

Generate free-form answers to culturally grounded questions written by native speakers (from MultiNativQA). The answer must be in the same language as the question. There are 4 languages: Bangla (Dhaka and Kolkata), English (Dhaka and Doha), Assamese (Assam) and Hindi (Delhi). Questions span 18 topics. **2A** allows one model per language, each trained only on its own language. **2B** requires a single multilingual model trained on all four languages. Ranking uses **BERTScore-F1** with a language-specific encoder (BanglaBERT / bert-base-uncased / IndicBERTv2), taken from layer 9, with no IDF weighting and no rescaling. ROUGE, METEOR, BLEU and script fidelity are reported as diagnostics only.

| Lang | Train | Dev | Dev-test | Blind test | mT5-base 2A | mT5-base 2B |
|---|---|---|---|---|---|---|
| bn | 13,909 | 1,883 | 3,667 | 500 | 0.5081 | 0.5086 |
| en | 12,973 | 1,820 | 3,435 | 500 | 0.5479 | 0.5465 |
| as | 1,131 | 157 | 545 | 500 | 0.5019 | **0.5272** |
| hi | 9,288 | 1,286 | 2,745 | 500 | 0.4719 | 0.4699 |
| All (macro) | | | | | | 0.5130 |

**Rules that shape the design**
- Dev-test must **not** be used for training. Use it only for final model selection and for reporting.
- Any pretrained model and any public data are allowed, but each must be documented.
- Up to 100 submissions/day. The latest submission per track counts.
- License is CC BY-NC-SA 4.0, so any released artifacts must stay non-commercial.

## 2. Timeline (today = 2026-11-11)

| Date | Milestone | Our internal goal |
|---|---|---|
| Oct 15, 2026 | Data released (done) | — |
| **Nov 11–24** | — | Phase 0–1: setup, EDA, reproduce baseline, metric study |
| **Nov 25 – Dec 22** | — | Phase 2: core systems (fine-tuning, RAG, MBR) |
| **Dec 23 – Jan 14** | — | Phase 3: ablations, ensembling, freeze 2–3 final configs |
| Jan 15 – 31, 2027 | Evaluation cycle (blind test) | Submit all 8 tracks + 2B-All, early and often |
| Jan 24, 2027 | Registration closes | **Register the team before Dec 1** |
| Feb 3, 2027 | Rankings published | Write analysis while waiting |
| **Feb 15, 2027** | System paper due (4 pages + refs) | Full draft by Feb 8 |
| Mar 26, 2027 | Notification | — |
| Apr 16, 2027 | Camera-ready | — |
| Jun 1–5, 2027 | BLP @ NAACL 2027, San Francisco | Poster/talk |

## 3. Key observations → research hypotheses

1. **The metric is BERTScore F1 without rescaling, so answer length and style matter as much as content.** Precision drops with verbose answers, and recall drops with terse ones. LLMs used zero-shot tend to over-generate.
   - **H1:** Calibrating answer length and register to the reference distribution (per language and per category) gives large gains, possibly more than switching to a bigger model.
2. **Assamese is low-resource (1.1k train) but close to Bangla, sharing the Bengali–Assamese script.** The baseline already gains +2.5 BS-F1 for Assamese in 2B.
   - **H2:** Cross-lingual transfer works best from related languages. Bangla→Assamese transfer gives most of the 2B gain, and Hindi/English contribute little to Assamese.
3. **NativQA questions come from search-style queries, so many questions are near-duplicates or templated across regions.**
   - **H3:** A retrieval system that finds the nearest training question and reuses its answer (or feeds it to the generator as an in-context example) is a strong baseline that is cheap to build. Retrieval-augmented generation should beat pure fine-tuning.
4. **The metric is known, deterministic and cheap to compute,** so we can optimize for it directly at decode time.
   - **H4:** Minimum-Bayes-Risk (MBR) decoding with BERTScore as the utility, applied over N samples (or over the outputs of several systems), gives consistent gains on all tracks.
5. **Answers must stay in the language of the question.** Script fidelity is reported, and Hindi/Assamese outputs from LLMs often drift into English or the wrong script.
   - **H5:** Constrained or penalized decoding (filtering by script, or giving a logit bonus to the target script) removes language drift and adds measurable BS-F1.

## 4. Experimental plan

### Phase 0: Setup (Nov 11–17)
- [ ] Register the team on EvalAI (challenge 2738) and join the BLP Slack.
- [ ] Clone the repo, run `python data/prepare_data.py`, and confirm the split sizes match the table above.
- [ ] Reproduce the mT5-base baseline on dev-test with `scorer/task.py`. Our numbers must match the official ones before we trust our pipeline.
- [ ] Make a dry-run submission to the dev phase to validate the format end to end.
- [ ] Ask the organizers: (a) Is **web search or retrieval at test time** allowed? (b) Can 2A models be initialized from multilingual LLMs? We assume yes, since "any pre-trained model" is allowed. (c) Can we train on train+dev for the final submission? Record the answers in the paper.

### Phase 1: Data and metric analysis (Nov 15–24)
- [ ] EDA covering answer-length distribution (tokens/characters) per language × region × category, script mix, and duplicate or near-duplicate questions (both within train and between train and dev-test).
- [ ] **Metric probing:**
  - Oracle upper bounds: choose the best training answer for each question (retrieval oracle).
  - Effect of truncating or padding the reference.
  - How BS-F1 changes as a function of the hypothesis/reference length ratio.
  - A "constant answer" degenerate baseline, which shows the score floor.
- [ ] Trivial baselines: (i) copy the question, (ii) category-mean answer, (iii) nearest-neighbor answer retrieved with BM25 and with multilingual-e5 / LaBSE / BGE-M3.

### Phase 2: Core systems (Nov 25 – Dec 22)

| ID | System | Notes |
|---|---|---|
| S1 | Seq2seq fine-tune: mT5-large/XL, mT0-XL, BanglaT5 (bn), IndicBART | Strong for short, reference-like answers |
| S2 | LoRA/QLoRA on decoder LLMs: Qwen2.5/3-7B, Gemma-3 (4B/12B), Llama-3.x-8B, Aya-Expanse-8B | Use the provided `finetune_llm_lora.py` as the starting point |
| S3 | Zero-shot and few-shot prompting of strong open LLMs, with and without length instructions | Shows how far an untuned model gets |
| S4 | **RAG over training data:** retrieve the top-k similar train QA pairs and use them as in-context examples or fine-tuning context | Tests H3 |
| S5 | Optional RAG with external public sources (Wikipedia bn/as/hi dumps) | Only if the organizers allow it |
| S6 | **MBR decoding** (BERTScore utility) over N=8–16 samples per system | Tests H4 |
| S7 | Cross-system MBR/selection ensemble (S1+S2+S4) | Expected final system |

- In 2B, the single model is trained on mixed data. Compare temperature-based language sampling (oversampling Assamese) against natural proportions.
- In 2A, use the same architecture per language so the 2A vs 2B comparison is clean. That comparison becomes a main finding of the paper.
- Add language and script control to every system: language tag in the prompt, script-ratio filter in post-processing, and regeneration on failure.

### Phase 3: Ablations and finalization (Dec 23 – Jan 14)
- [ ] Length control: target the per-category median length, and compare learned length tokens with truncation.
- [ ] Transfer study for 2B: train with and without each source language, and measure the effect on Assamese (H2).
- [ ] Data mixing: train only vs train+dev.
- [ ] Freeze the 2–3 final configurations and write a script that regenerates them, keeping seeds fixed.

### Phase 4: Evaluation cycle (Jan 15–31)
- Submit a safe run on day 1 (the best single system), then submit improvements. Only the latest run counts, so **always finish with the best one**.
- Keep a submission log with run ID, config and dev-test score.

## 5. Evaluation protocol (for the paper)
- Tune on **dev**, report on **dev-test**, and give official numbers on the **blind test**.
- Primary metric: BS-F1 per track. Also report BS-P/R, ROUGE-L, chrF++ and script fidelity.
- Run 3 seeds for the main systems and report the mean ± std, plus paired bootstrap significance against the baseline.
- **Beyond the metric:** run a small human or LLM-judge evaluation (about 100 items per language, correctness from 1 to 3) to check whether BS-F1 gains reflect real correctness. If they don't, that becomes a valuable critical finding.
- Error analysis by category (18 topics) and by region (Dhaka vs Kolkata for Bangla, Dhaka vs Doha for English).

## 6. Paper outline (4 pages + references, ACL template)

**Title:** `<Team> at BLP-2027 Task 2: <e.g., Retrieval-Augmented, Metric-Aware Decoding for Multilingual Cultural QA>`

1. **Introduction** (0.5 p): the task, why cultural QA is hard, our contributions (3 bullets).
2. **Related work** (0.3 p): NativQA/MultiNativQA, BLP-2023/2025 shared tasks, Indic LLMs, MBR decoding, cultural benchmarks (BLEnD, CulturalBench).
3. **Data and metric analysis** (0.5 p): length/script statistics and BS-F1 sensitivity. One figure.
4. **System** (1 p): retrieval → generator (fine-tuned) → MBR → language/script filter. One pipeline diagram.
5. **Experiments and results** (1 p): main table (8 tracks + 2B-All), 2A vs 2B, ablations.
6. **Analysis** (0.5 p): Assamese transfer, per-category errors, human/LLM-judge vs BS-F1.
7. **Conclusion** (0.2 p) + **Limitations** + **Ethics** (these don't count toward the page limit, but they're required).

Run ACL pubcheck before submitting, because non-conforming papers are rejected without review.

## 7. Compute and tooling
- 1×24–48 GB GPU is enough for QLoRA on 7–12B models and for mT5-large. XL-size full fine-tuning needs ≥80 GB or DeepSpeed.
- Stack: HF Transformers, PEFT, vLLM (fast sampling for MBR), `bert-score`, FAISS, W&B or MLflow for tracking.
- Repo layout: `configs/`, `src/{retrieval,train,decode,mbr}`, `runs/`, `submissions/`, `paper/`.

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Assamese has too little data and the test set (500) is as large as train+dev combined | Transfer from Bangla, oversampling, retrieval |
| Accidentally overfitting to dev-test | Use dev-test only for the final checks, and log every time we use it |
| External retrieval is disallowed | The main system relies only on train-set RAG |
| BS-F1 rewards style over correctness | Human/LLM-judge check, discussed openly in the paper |
| Last-minute submission failure | Validate with `format_checker` and submit early in the evaluation window |

## 9. Expected contributions
1. A strong system for all 8 tracks + 2B-All, using retrieval, a fine-tuned generator and metric-aware MBR.
2. A controlled **2A vs 2B** comparison that quantifies cross-lingual transfer, especially Bangla→Assamese.
3. An analysis of **BERTScore's sensitivity to length and style** for cultural QA, with a small correctness study.
