---
name: blp-task2
description: Develop, evaluate, compare, and package systems for BLP-2027 Task 2 multilingual cultural question answering in Bengali, English, Assamese, and Hindi. Use for this repository's data audits, LoRA/QLoRA experiments, generation, official BERTScore evaluation, checkpoint selection, and submission preparation.
---

# BLP Task 2

Work from evidence recorded in the repository and leave experiments reproducible.

## Invariants

- Treat `official/` as an upstream dependency. Populate it with `scripts/download_data.py`; do not edit or commit it.
- Train on `train` and tune on `dev`. Keep `dev_test` reporting-only and never use it for training, checkpoint selection, prompt selection, retrieval fitting, or early stopping.
- Optimize the official macro BERTScore F1 across `bn`, `en`, `as`, and `hi`; report per-language scores so Assamese is not hidden by the aggregate.
- The language splits are culturally related but are not sentence-aligned translations. Do not construct cross-language positives merely because examples share a row position, category, or topic.
- Preserve IDs and required prediction fields exactly. Run the official format checker before packaging any submission.
- Keep model weights, downloaded data, checkpoints, caches, raw generations, and credentials out of Git. Commit source, configuration, documentation, compact metrics, and small reproducibility artifacts.

## Choose the workflow

- For setup, data rules, known results, and current experiment state, read [references/project-state.md](references/project-state.md).
- For training or generation, inspect `scripts/train_lora.py` and the matching launcher. Prefer resumable generation and an isolated output directory per experiment.
- For evaluation or submission packaging, use the commands in `README.md` and the official scorer/format checker. Select checkpoints on the full `dev` BERTScore, not training loss alone.
- For research changes, start with the controlled generator protocol in `EXECUTION_PLAN.md`. Treat retrieval and contrastive learning in `NOVEL_APPROACH_PLAN.md` as optional experiments that require a measured dev gain; they are not the current default.

## Experiment discipline

Change one important factor at a time and record the base model, subtask, prompt style, sampling policy, sequence limits, seed, checkpoint, and full per-language metrics. Use a short smoke test before a costly run. When comparing runs, confirm that their split, scorer, generation limits, and example coverage match.

For 2B, allow the model to infer answer detail from the question instead of adding a hard short/long label. The current launcher uses the `complete` prompt, metadata tags, language sampling alpha `0.5`, up to seven epochs with early stopping, a 512-token training limit, and 300 generated tokens. These are an experiment baseline, not immutable rules.

Before resuming an interrupted job, inspect its trainer state and artifacts. Never assume that a checkpoint directory means training completed.
