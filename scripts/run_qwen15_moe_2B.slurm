#!/bin/bash
#SBATCH --job-name=blp-qwen15-moe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

# Load the CUDA/Python modules required by your cluster before this point, or
# submit from an environment where they are already available.
PROJECT_ROOT="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
SEED="${SEED:-42}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/qwen15_moe_lora_2B_seed${SEED}}"

cd "$PROJECT_ROOT"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

"$PYTHON_BIN" scripts/train_moe_lora.py \
  --model "$MODEL" \
  --model-name Qwen2.5-1.5B-MoE-LoRA-2B \
  --load-in-4bit \
  --output-dir "$OUTPUT_DIR" \
  --prompt-style complete \
  --metadata-tags \
  --language-sampling-alpha 0.5 \
  --epochs 3 \
  --lr 1e-4 \
  --batch-size 2 \
  --grad-accum 16 \
  --max-length 512 \
  --expert-rank 8 \
  --shared-rank 8 \
  --num-experts 4 \
  --top-k 2 \
  --lora-alpha 16 \
  --router-aux-coefficient 0.01 \
  --eval-samples 0 \
  --eval-strategy epoch \
  --save-total-limit 3 \
  --early-stopping-patience 1 \
  --early-stopping-threshold 0.001 \
  --seed "$SEED" \
  --train-only
