# BLP-2027 Task 2: Multilingual Cultural QA

Our system for the [BLP-2027 shared task](https://multilingual-qa.github.io). The research plan is in [RESEARCH_PLAN.md](RESEARCH_PLAN.md), and repository-aware AI agents can use the [`blp-task2` skill](skills/blp-task2/SKILL.md).

The four-expert MoE-LoRA HPC experiment is documented in [MOE_EXPERIMENT_PLAN.md](MOE_EXPERIMENT_PLAN.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and git. PyTorch is installed from the CUDA 12.8 index, which is required for RTX 50-series GPUs.

```bash
uv sync
uv run python scripts/download_data.py --encoders
uv run pytest
```

`download_data.py` clones the [official repository](https://github.com/AridHasan/blp27_task2) into `official/` (or pulls it if it already exists) and checks the split sizes against the published numbers. With `--encoders` it also caches the three BERTScore encoders used by the official scorer. Run it again on Jan 15, 2027 to pick up the blind test set.

## Layout

```
official/          upstream repo: data, scorer, format checker (do not edit)
src/blp27/         our package
scripts/           command-line entry points
scripts/*.slurm    HPC training launchers
tests/             data sanity tests
skills/            reusable agent workflows and project state
```

## Data

```python
from blp27.data import load_split

train = load_split("train")
dev_as = load_split("dev", langs=("as",))
```

Splits: `train`, `dev`, `dev_test`, `test`. Use `dev` for tuning. `dev_test` is for reporting only and must never be used for training.

## Scoring and submission

```bash
uv run python official/scorer/task.py -g official/data/dev_test/all.jsonl -p runs/<run>/task.jsonl
uv run python official/format_checker/task.py -p task.jsonl --test-file official/data/test/all.jsonl
```

## Current experiment

The balanced Gemma 2B experiment is launched with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_gemma4b_balanced_complete_2B.ps1
```

It uses balanced multilingual sampling, answer-preserving truncation, adaptive natural answer length, early stopping, and full-dev official BERTScore checkpoint selection. The last run was intentionally stopped after roughly 2.2 epochs; its checkpoints are local generated artifacts, not a completed result. See the skill's [project state](skills/blp-task2/references/project-state.md) for recorded baselines and protocol.
