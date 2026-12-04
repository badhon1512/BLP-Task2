# Project state and protocol

## Task

BLP-2027 Task 2 is multilingual cultural question answering in Bengali (`bn`), English (`en`), Assamese (`as`), and Hindi (`hi`). This repository currently focuses on subtask 2B. The official metric is macro BERTScore F1 across the four languages.

The dataset is not a parallel corpus. Its language files share broad categories but mostly contain independent, locally grounded questions. An audit found only 22 normalized exact cross-language question groups and several category inconsistencies, so row-wise or category-wise cross-language contrastive positives are unsafe.

## Split policy

- `train`: parameter fitting and retrieval-index construction.
- `dev`: early stopping, prompt and hyperparameter tuning, checkpoint selection, ablations.
- `dev_test`: reporting only; never feed it into a training or selection decision.
- `test`: blind submission data when released.

## Reproducible commands

```powershell
uv sync
uv run python scripts/download_data.py --encoders
uv run pytest
uv run ruff check .
```

Current controlled 2B experiment:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_gemma4b_balanced_complete_2B.ps1
```

Official scoring and validation:

```powershell
uv run python official/scorer/task.py -g official/data/dev/all.jsonl -p runs/<run>/predictions.jsonl
uv run python official/format_checker/task.py -p task.jsonl --test-file official/data/test/all.jsonl
```

Use the test file that corresponds to the prediction split; do not validate dev predictions against blind-test IDs.

## Recorded results

The best completed run recorded before the balanced experiment was stopped is Gemma-3-4B-it QLoRA 2B on `dev_test`: macro BERTScore F1 `0.5234` (`bn 0.5093`, `en 0.5549`, `as 0.5189`, `hi 0.5105`). Earlier references were mT5 `0.5130` and Qwen2.5-1.5B `0.4792`. A concise-prompt control scored `0.5193`.

Treat these values as historical evidence, not automatically comparable leaderboards. Verify prediction coverage and the exact scorer output before citing them.

## Interrupted balanced run

`runs/gemma4b_balanced_complete_2B` was deliberately stopped after roughly 2.2 epochs. Checkpoints 1166 and 2332 were preserved; their recorded dev losses were approximately 2.2128 and 2.2381. The run did not complete checkpoint-wise full-dev generation and official selection, so do not label it trained or better than the completed Gemma run.

## Submission artifact

The last locally prepared development-format archive was `submissions/Gemma-3-4B-it-QLoRA-2B_dev_submission.zip`, containing 10,392 rows and passing the format check at creation time. Generated submission archives are intentionally ignored by Git and must be regenerated or transferred separately.

## Current research priority

The safest next comparison is controlled multilingual generator training with balanced language exposure, answer-preserving truncation, adaptive natural answer length, early stopping, and full-dev BERTScore checkpoint selection. Only add retrieval, contrastive learning, or mixture-of-experts routing after a clean generator baseline, and keep such additions only when their per-language dev gains justify the complexity.

## MoE-LoRA HPC screen

The routed-expert implementation and HPC protocol are in `MOE_EXPERIMENT_PLAN.md`. It uses a frozen Qwen2.5-1.5B base, a shared LoRA path, four unlabeled LoRA experts, and learned top-2 token routing. Screen it against the existing Qwen LoRA result before scaling to Gemma. Embedding LoRA is a separate gated ablation, not part of the initial routing run.
