# Agent guidance

Use the repository-local `blp-task2` skill in `skills/blp-task2/` for BLP-2027 Task 2 work. Read its project-state reference before starting or resuming training, evaluation, checkpoint selection, or submission packaging.

Keep `official/`, `models/`, `runs/`, `submissions/`, virtual environments, caches, and secrets untracked. Preserve the split policy: train on `train`, tune on `dev`, and use `dev_test` only for reporting. Verify source changes with `uv run pytest` and `uv run ruff check .` when the environment is available.
