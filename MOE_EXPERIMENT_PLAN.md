# MoE-LoRA Experiment Plan for BLP Task 2B

## Objective

Test whether conditional parameter specialization improves multilingual cultural QA without training or serving several complete language models. The system keeps one frozen decoder model and adds:

- one shared LoRA path that is always active;
- four trainable LoRA experts in every adapted attention and MLP projection;
- a token-level router that activates the top two experts;
- an auxiliary load-balancing loss to discourage expert collapse.

The experts receive no language labels. After training, routing is analysed by language, category, region, layer, and example. A useful result must improve answer quality, not merely show that the router can identify scripts.

## Why screen on Qwen 1.5B

The implementation was validated locally on both Gemma-3-4B and Qwen2.5-1.5B. With the intended four experts and rank 8, an eight-example Gemma smoke run took about 107 seconds on an RTX 5060 Laptop GPU, while the corresponding Qwen run took about 9 seconds. Therefore:

1. run the complete scientific screen on Qwen2.5-1.5B;
2. scale the design to Gemma only if routing is healthy and the Qwen MoE materially improves over the Qwen single-LoRA baseline;
3. do not spend a multi-day Gemma allocation before passing those gates.

The previous Qwen single-LoRA reference is `0.4792` macro BERTScore F1. The strongest completed Gemma reference is `0.5234`; it is a later scale-up target, not the fair comparison for the Qwen screen.

## Data and evaluation rules

- Train only on `official/data/train`.
- Use `official/data/dev` for early stopping, checkpoint selection, routing analysis, and ablations.
- Keep `dev_test` reporting-only. Evaluate it once after the complete design is frozen.
- Sample languages with probability proportional to `n_language**0.5` so Assamese receives more training exposure.
- Report macro BERTScore F1 and all four language scores.
- Compare runs only when prompt, generation limit, split, coverage, seed, and scorer are identical.

## Experiment ladder

| ID | System | Purpose | Continue when |
|---|---|---|---|
| E0 | Existing Qwen 1.5B single LoRA | Fair baseline | Reproduce the recorded score/configuration |
| E1 | Qwen + shared rank-8 LoRA + four rank-8 experts, top-2 routing | Main MoE screen | Router does not collapse and dev macro improves |
| E2 | E1 with top-1 routing | Test whether harder specialization helps | Better score or substantially lower inference cost |
| E3 | E1 with static language routing | Determine whether the learned router adds value beyond known language labels | Learned routing matches or beats static routing |
| E4 | Shared embedding LoRA, rank 4 | Test script-level adaptation | Run only after E1; implement as a separate ablation |
| E5 | Gemma-3-4B MoE-LoRA | Scale-up | Run only after E1 beats E0 by at least `0.005` macro |

E4 is deliberately not mixed into E1. Embedding adaptation changes both input representation and output vocabulary behaviour, making it impossible to attribute an initial gain to expert routing. The current implementation covers E1/E2; embedding LoRA remains a gated follow-up.

## Primary HPC run

Prepare the environment and cache the model and official scorer encoders on a login or transfer node. Then submit:

```bash
mkdir -p logs
sbatch scripts/run_qwen15_moe_2B.slurm
```

The job uses the following core configuration:

```text
base model: Qwen/Qwen2.5-1.5B-Instruct
quantization: 4-bit NF4
experts: 4
active experts: top 2
expert rank: 8
shared rank: 8
LoRA alpha: 16
router auxiliary coefficient: 0.01
prompt: complete + language/region/category metadata
language sampling alpha: 0.5
max training length: 512
epochs: up to 3
early stopping: 1 full-dev loss evaluation
generated answer limit: 300 tokens
```

The training command resumes automatically from the last checkpoint under the same output directory. Do not change architecture or sampling arguments when resuming.

## Dev generation, routing analysis, and scoring

After training completes:

```bash
export MODEL="Qwen/Qwen2.5-1.5B-Instruct"
export RUN="runs/qwen15_moe_lora_2B_seed42"
export EVAL="$RUN/dev_eval"

.venv/bin/python scripts/train_moe_lora.py \
  --model "$MODEL" \
  --load-in-4bit \
  --adapter "$RUN/adapter" \
  --output-dir "$EVAL" \
  --predict-split dev \
  --prompt-style complete \
  --metadata-tags \
  --max-new-tokens 300 \
  --gen-batch-size 16 \
  --routing-analysis-per-language 500 \
  --analysis-batch-size 8 \
  --resume-generation

.venv/bin/python official/scorer/task.py \
  -g official/data/dev/all.jsonl \
  -p "$EVAL/predictions.jsonl" \
  --output-json "$EVAL/scores.json"
```

If generation is interrupted, submit the same command with the same output directory. `--resume-generation` reuses completed batches.

The analysis produces:

- `routing_records.jsonl`: per-example expert probabilities, selection rates, entropy, and layer distributions;
- `routing_summary.json`: mean expert use and dominant expert by language and category;
- `predictions.jsonl`: official-format answers;
- `scores.json`: official evaluation metrics after running the scorer.

## Checkpoint selection protocol

Training selects the saved final adapter using full-dev loss. For a publication-quality result, evaluate every retained epoch checkpoint with the same full-dev generation settings:

```bash
.venv/bin/python scripts/train_moe_lora.py \
  --model "$MODEL" \
  --load-in-4bit \
  --adapter "$RUN/checkpoints/checkpoint-<step>" \
  --output-dir "$RUN/checkpoint_eval/checkpoint-<step>" \
  --predict-split dev \
  --prompt-style complete \
  --metadata-tags \
  --max-new-tokens 300 \
  --skip-routing-analysis \
  --resume-generation
```

Score each prediction file and select the checkpoint with the best full-dev macro BERTScore, not the lowest loss alone.

## Routing diagnostics and stopping gates

Before accepting the experiment, check:

1. No expert receives more than 70% of selections across the complete analysis set.
2. Mean router entropy is not effectively zero from the first epoch.
3. Assamese examples do not collapse onto an expert unused by the higher-resource languages.
4. The learned router shows category or question-type variation beyond trivial language/script separation.
5. E1 improves Qwen E0 by at least `0.005` macro BERTScore without reducing any language by more than `0.005`.

If E1 passes, repeat seeds `17`, `42`, and `73`. If it fails, run E2 once and inspect routing; do not scale to Gemma unless one routing configuration beats E0.

## Repeated seeds

```bash
for seed in 17 42 73; do
  sbatch --export=ALL,SEED="$seed",OUTPUT_DIR="runs/qwen15_moe_lora_2B_seed${seed}" \
    scripts/run_qwen15_moe_2B.slurm
done
```

Run the extra seeds only after the seed-42 screen passes the performance and routing gates.

## HPC preparation checklist

- The repository and `official/` data are present on a high-throughput filesystem.
- The Python environment matches `uv.lock`, or an equivalent CUDA-compatible environment is activated.
- Qwen weights and all three official BERTScore encoders are already cached if compute nodes have no internet.
- `HF_HOME` points to persistent storage, not a small home quota.
- The Slurm GPU and CUDA module names are adjusted for the cluster.
- `logs/` exists before `sbatch` is called.
- Generated `runs/` artifacts are backed up separately; they are intentionally ignored by Git.

## Implementation files

- `src/blp27/moe_lora.py`: MoE-LoRA layer injection, adapter-only checkpointing, routing loss, and summaries.
- `scripts/train_moe_lora.py`: training, resume, generation, analysis, and adapter reload.
- `scripts/run_qwen15_moe_2B.slurm`: configurable Slurm training job.
- `tests/test_moe_lora.py`: adapter injection, gradients, sparsity, and checkpoint round-trip tests.
