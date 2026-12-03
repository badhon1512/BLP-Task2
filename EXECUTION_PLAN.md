# BLP-2027 Task 2 — Focused Execution Plan

*Updated 2026-11-13. This is the operational plan; `RESEARCH_PLAN.md` remains the broader research agenda.*

The proposed research contribution and its ablations are specified in `NOVEL_APPROACH_PLAN.md`.

## Goal and current evidence

Primary goal: beat the official mT5-base baseline on every language and on 2B-All, then improve the
system with retrieval and candidate selection without using dev-test for tuning.

| System | bn | en | as | hi | 2B-All |
|---|---:|---:|---:|---:|---:|
| Official mT5-base 2B | 0.5086 | 0.5465 | 0.5272 | 0.4699 | 0.5130 |
| Qwen2.5-1.5B LoRA 2B | 0.4613 | **0.5582** | 0.4589 | 0.4383 | 0.4792 |
| Gap | -0.0473 | +0.0117 | -0.0683 | -0.0316 | -0.0338 |

The current Qwen run is useful as an English candidate but is not the system to scale. Gemma-3-4B
QLoRA is in progress, but its result should be treated as one data point, not as the next default.

## Rules for all experiments

1. Tune and select on `dev`; touch `dev_test` only at named release gates.
2. Log config, seed, per-language score, answer-length ratio, script fidelity, runtime, and artifact path.
3. Select checkpoints by generated-answer BERTScore F1, not validation loss.
4. Compare systems on the same examples. For Assamese, report 5-fold cross-validation on train+dev
   during development because the 157-item dev split is noisy.
5. Do not start a full four-language run until a 10–20% training pilot and full-dev generation show a
   credible gain.
6. A change advances only if it improves 2B macro F1 by at least 0.003 or a target language by 0.005
   without materially harming the others.

## Stage 1 — Repair the evaluation loop (highest priority)

Implement these before launching another large training sweep:

- Generate on the complete dev set at each saved checkpoint and choose the checkpoint with the best
  macro BERTScore F1. Keep eval loss as a diagnostic only.
- Add per-language metrics and macro averaging to training reports.
- Add answer diagnostics: character/token length ratio versus references, empty output, repetition,
  target-script ratio, and truncation rate.
- Separate `tune` and `report` commands so a training script cannot silently score dev-test.
- Save a machine-readable run manifest and a leaderboard CSV/JSON.

Release gate A: reproduce the official mT5 baseline within 0.002 on all four languages. Until this
passes, model comparisons are not trustworthy.

## Stage 2 — Cheap baselines that reveal the opportunity

Run these on dev before more full fine-tuning:

1. **BM25 nearest-answer baseline**, restricted to the same language.
2. **BGE-M3 dense retrieval**, same-language and all-language variants.
3. **Hybrid retrieval**, combining normalized BM25 and dense scores; tune the mixing weight on dev.
4. Retrieval confidence analysis: plot score versus question similarity and category/region match.
5. Oracle top-k analysis: among the top 10 retrieved training answers, measure the best possible
   BERTScore. This tells us whether retrieval deserves engineering effort.

Use retrieval directly when confidence is high; otherwise pass the top 2–3 QA pairs to the generator.
For 2B, use one multilingual retriever/configuration. For 2A, tune retrieval per language.

Release gate B: continue with RAG only if hybrid retrieval beats the Qwen run on at least two weak
languages or its top-10 oracle shows at least 0.03 headroom over the best generator.

## Stage 3 — Strong generator, controlled experiment

Evaluate only two generator families initially:

- **mT5-base/large** as the metric-aligned seq2seq control.
- **One 4B multilingual decoder**: finish Gemma-3-4B, then compare with Qwen3-4B only if Gemma does
  not clear gate C. Use 4-bit QLoRA and the same data/evaluation protocol.

Training changes:

- Use temperature-balanced sampling for 2B, with language probability proportional to
  `n_language^0.5`; compare against natural sampling.
- Guarantee that the complete answer remains inside the training sequence. Truncate the prompt before
  truncating the answer and record every truncation.
- Add explicit language, region, and category tags.
- Train concise/reference-style answers; tune `max_new_tokens` and a length target per language on dev.
- Reject or regenerate empty, wrong-script, and strongly repetitive answers.
- For Assamese, compare: natural 2B, balanced 2B, and Bangla+Assamese transfer. Do not train a large
  Assamese-only model unless it beats multilingual transfer in cross-validation.

Release gate C: a generator must beat mT5-base 2B macro (0.5130) on the official dev-test only after it
has won on dev. Otherwise retain mT5 as the backbone and spend compute on retrieval/selection.

## Stage 4 — Retrieval-augmented generation

Construct the prompt with the top 2–3 retrieved QA pairs plus the target question. Train with retrieved
contexts, including deliberately imperfect neighbors, so inference matches training. Test:

- generator only;
- direct retrieved answer;
- RAG generation;
- confidence-gated routing between retrieval and generation.

Keep an explicit leakage guard: the query row must never retrieve itself, and retrieval indices must be
built only from the allowed training split.

## Stage 5 — Candidate selection and final ensemble

For each question, form a small candidate pool: greedy generator output, 3 sampled outputs, the direct
retrieval answer, and outputs from the best seq2seq and decoder models. Then compare:

1. length/script/repetition filtering;
2. consensus MBR using the official language-specific BERTScore encoder;
3. a dev-trained selector using retrieval confidence, candidate consensus, and length features.

Do not use more than 4 sampled generations until N=4 shows a measurable gain; generation is currently
the dominant runtime. The final 2B submission must use the same named model and pipeline for all four
languages, as required by the task.

## Immediate experiment queue

| Priority | Experiment | Cost | Decision produced |
|---:|---|---|---|
| 1 | Finish and score the existing Gemma 2B run | already paid | Keep/discard Gemma backbone |
| 2 | mT5 reproduction on dev | low–medium | Validate scorer and establish control |
| 3 | BM25 + BGE-M3 + hybrid retrieval on dev | low | Quantify retrieval value |
| 4 | Dev-BERTScore checkpoint selection | medium code change | Fix model-selection mismatch |
| 5 | Balanced-sampling pilot on Assamese + Bangla | medium | Test the main transfer hypothesis |
| 6 | Full best-generator 2B run | high | Candidate for release gate C |
| 7 | RAG and confidence gate | medium | Main system contribution |
| 8 | N=4 candidate MBR | medium | Final incremental gain |

## Expected final system

`language-aware hybrid retrieval -> confidence gate -> fine-tuned multilingual generator -> candidate
filtering -> BERTScore-consensus selection`

For 2A, use the best per-language component discovered by the same ablations. For 2B, freeze one
multilingual pipeline and configuration across all languages. Preserve mT5 as the safe submission until
a challenger passes every gate.
