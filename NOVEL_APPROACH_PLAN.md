# CARMA-QA: Novel System Plan for BLP-2027 Task 2

> Status: optional research track, not the current default. The immediate priority is the controlled balanced-generator protocol in `EXECUTION_PLAN.md`. Retrieval or contrastive components should be adopted only after a clean full-dev ablation demonstrates a gain, especially for Assamese.

*Created 2026-11-13. CARMA-QA = Cultural Answer-Reward Mining and Alignment for QA.*

## Research claim

The dataset is multilingual but not parallel. We therefore should not align arbitrary English,
Bangla, Assamese, and Hindi rows as translation positives. Instead, use the reference answers during
training to discover which examples are genuinely useful to one another.

**Core hypothesis:** a retriever trained from answer-level utility, cultural metadata, and
counterfactual negatives will select better demonstrations than a generic multilingual retriever;
metric-aware candidate distillation will then turn those demonstrations into higher-BERTScore answers.

The proposed system is:

`query + language/region/category -> answer-aware contrastive retriever -> confidence-gated RAG ->`
`multilingual generator -> candidate utility selector`

## 1. Answer-aware contrastive retrieval

### Why contrastive learning is still valid

Parallel translations are only one possible source of positive pairs. Here, positives and negatives can
be mined from the QA supervision itself. During training, every row has a gold answer. At test time,
the retriever uses only the question and metadata.

### Candidate representation

- Query encoder input: `[language] [region] [category] question`.
- Memory encoder input: `[language] [region] [category] question [answer]`.
- Initialize both encoders from BGE-M3 or another multilingual embedding model.
- Build the searchable memory only from the permitted training split.

### Leave-one-out pair mining

For each training query `i`, exclude its own record and score candidate memory rows `j` using a teacher
utility:

`U(i,j) = answer_similarity(i,j) + question_similarity(i,j) + metadata_compatibility(i,j)`

Use the official language-specific BERTScore encoder for same-language answer similarity. Initially mine
within language; add cross-language examples only after explicit translation and confidence filtering.

- **Positive:** high answer similarity and compatible category/region.
- **Easy negative:** different category and low question similarity.
- **Hard negative:** similar question but low answer similarity.
- **Cultural counterfactual negative:** highly similar question/template but a different region or
  cultural entity produces a different answer.
- **Uncertain pair:** neither positive nor negative; mask it out rather than introducing label noise.

Train with soft, graded InfoNCE targets derived from `U`, not a brittle binary label. Filter hard
negatives whose answers remain semantically close to avoid false-negative damage.

### Assamese transfer

Use three memories in an ablation:

1. Assamese only;
2. Assamese + Bangla candidates retrieved by a frozen multilingual encoder;
3. Assamese + translated Bangla candidates that pass round-trip and answer-consistency filters.

Do not directly force arbitrary Bangla and Assamese rows together. A cross-lingual pair becomes a
positive only when the mined questions and answers are both semantically compatible.

## 2. Culture-aware confidence routing

Not every question benefits from RAG. Learn a small router from dev/cross-validation features:

- top-1 and top-2 retrieval scores and their margin;
- lexical overlap;
- category and region agreement;
- retriever uncertainty;
- exact/near-duplicate flag;
- estimated answer-length match.

Routing actions:

- **High confidence:** use or lightly rewrite the retrieved answer.
- **Medium confidence:** generate with the top 2–3 retrieved QA demonstrations.
- **Low confidence:** generate without retrieval to avoid contaminating the answer.

This is especially important for region-sensitive questions, where a semantically similar example from
another region can be actively misleading.

## 3. Retrieval-conditioned multilingual generator

Use the best model that passes the gates in `EXECUTION_PLAN.md`, with mT5 as the safe control and one
4B multilingual decoder as the challenger.

Training input:

`language + region + category + retrieved examples + target question`

Training techniques:

- temperature-balanced language sampling (`p_l proportional to n_l^0.5`);
- context dropout, sometimes removing all retrieval, so the model remains robust;
- noisy-context training, adding one plausible but answer-incompatible example;
- explicit source markers so the model does not merge multiple retrieved answers;
- answer-preserving truncation and per-language length targets;
- script and repetition penalties during decoding.

For the single-model 2B rule, language/region/category are learned control tokens inside one shared
checkpoint. Do not introduce separate language adapters unless the organizers explicitly confirm they
count as one model.

## 4. Metric-aware candidate distillation

The official metric is known, so learn to choose outputs that score well without needing a reference at
test time.

### Cross-fitted preference construction

1. Split train into folds, ensuring normalized duplicate questions stay in the same fold.
2. Train/generate out of fold so every preference example is produced by a model that did not train on
   that row.
3. For each question, create 4–6 candidates:
   - greedy generator;
   - two sampled generations;
   - direct retrieved answer;
   - retrieval-conditioned generation;
   - optional mT5 candidate.
4. Score candidates against the gold answer with official BERTScore F1.
5. Apply safeguards for wrong script, repetition, unsupported entities, and pathological length.
6. Create preferred/rejected pairs only when the utility margin is reliable.

### Two implementation levels

- **Low risk:** train a lightweight candidate selector using question, candidate, retrieval, length,
  script, and consensus features.
- **Higher potential:** preference-tune the generator with DPO/ORPO on the cross-fitted pairs, thereby
  distilling expensive candidate selection into one-pass generation.

Report both BERTScore and factual/cultural correctness on a manually reviewed sample so metric
optimization does not silently reward fluent but incorrect answers.

## 5. Duplicate-aware evaluation

The released data contains exact and near duplicates across splits and a small amount of language and
category noise. Preserve the official score, but also report:

- full dev/dev-test score;
- score after removing exact train overlaps;
- score by retrieval-confidence bucket;
- score by region and category;
- mislabeled-script and category-conflict error counts.

This makes a retrieval gain credible: readers can see whether it generalizes beyond memorized duplicate
questions.

## 6. Experiment ladder and gates

| ID | Experiment | Main question | Advance when |
|---|---|---|---|
| E0 | mT5 and current decoder controls | What is the trustworthy baseline? | Reproduced within 0.002 |
| E1 | Frozen BGE-M3 retrieval | Does generic semantic retrieval help? | Beats BM25 on dev |
| E2 | Answer-aware soft contrastive retriever | Does gold-answer utility improve neighbors? | +0.005 end-to-end F1 |
| E3 | Add cultural counterfactual negatives | Does region-sensitive retrieval improve? | Gains on region-sensitive subset without macro loss |
| E4 | Confidence routing | When should retrieval be trusted? | Beats always-RAG and never-RAG |
| E5 | Retrieval-conditioned generator | Can selected examples improve generation? | Beats best generator by 0.005 macro |
| E6 | Candidate selector | Can metric utility be predicted at test time? | Beats greedy decoding by 0.003 macro |
| E7 | Preference distillation | Can selection gains become one-pass gains? | Retains at least 70% of selector gain |
| E8 | Assamese mined transfer | Does selective Bangla transfer help? | +0.01 Assamese cross-validated F1 |

Stop an experiment after a 20% pilot if its retrieval recall/utility or generation F1 is below its
control. Run full training only for E2/E3/E5/E7 configurations that pass their pilot gate.

## 7. Required ablation table for the paper

The main table should isolate each contribution:

1. generator only;
2. + frozen generic retrieval;
3. + answer-aware contrastive training;
4. + cultural counterfactual negatives;
5. + confidence routing;
6. + candidate selector;
7. + preference distillation.

Report four languages and 2B macro, plus a separate Assamese transfer table. The primary novelty claim
depends on E2 and E3; the remaining components should be presented as complementary performance gains.

## 8. Recommended priority

Build E1–E3 first. They are cheaper than another large generator sweep, directly test the novel claim,
and produce reusable retrieval contexts for every later model. Then implement E4 and E5. Add candidate
selection only after the retriever-conditioned generator clearly beats the generator-only baseline.
