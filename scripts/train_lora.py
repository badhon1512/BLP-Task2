"""LoRA fine-tuning of a decoder LLM, followed by answer generation.

uv run python scripts/train_lora.py --subtask 2B --langs bn en as hi --output-dir runs/qwen15_2B
uv run python scripts/train_lora.py --subtask 2A --langs as --output-dir runs/qwen15_2A_as
"""

import argparse
import gc
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from blp27.data import LANGS, load_split, write_jsonl

LANGUAGE_NAMES = {"bn": "Bangla", "en": "English", "as": "Assamese", "hi": "Hindi"}
SYSTEM_PROMPTS = {
    "concise": (
        "You are a helpful assistant with deep knowledge of South Asian culture. "
        "Answer the user's question concisely and accurately, in the same language as the question."
    ),
    "complete": (
        "You are a helpful assistant with deep knowledge of South Asian culture. "
        "First judge how much detail the question needs. Answer directly, completely, and accurately "
        "in the same language as the question. Keep simple factual answers short, but for explanatory "
        "or cultural questions include the important context and supporting details. Do not omit essential "
        "information and do not add unrelated padding."
    ),
    "targeted": (
        "You are a helpful assistant with deep knowledge of South Asian culture. "
        "First judge how much detail the question needs. Answer directly, completely, and accurately "
        "in the same language as the question. Include important context for explanatory or cultural "
        "questions, while keeping simple factual answers short. Do not add unrelated padding."
    ),
}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_prompt(
    tokenizer,
    row: dict,
    prompt_style: str = "concise",
    target_words: int | None = None,
    metadata_tags: bool = False,
) -> str:
    tags = f"[{LANGUAGE_NAMES[row['lang']]}]"
    if metadata_tags:
        tags += f" [Region: {row['region']}] [Category: {row['category']}]"
    user_content = f"{tags} {row['question']}"
    if prompt_style == "targeted" and target_words is not None:
        user_content += (
            f"\nA typical answer for this language and topic is about {target_words} words. "
            "Use that only as a guide and choose the appropriate length for this specific question."
        )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPTS[prompt_style]},
        {"role": "user", "content": user_content},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode(
    tokenizer,
    row: dict,
    max_length: int,
    prompt_style: str = "concise",
    metadata_tags: bool = False,
) -> dict:
    prompt_ids = tokenizer(
        build_prompt(tokenizer, row, prompt_style=prompt_style, metadata_tags=metadata_tags),
        add_special_tokens=False,
    )["input_ids"]
    answer_ids = tokenizer(row["answer"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(answer_ids) > max_length:
        # Questions are normally short, but preserve supervision from the answer if a
        # rare long prompt would otherwise consume the complete sequence budget.
        max_prompt_tokens = max(32, max_length - len(answer_ids))
        prompt_ids = prompt_ids[-max_prompt_tokens:]
        answer_ids = answer_ids[: max_length - len(prompt_ids)]
    return {
        "input_ids": prompt_ids + answer_ids,
        "labels": [-100] * len(prompt_ids) + answer_ids,
    }


def resample_languages(rows: list[dict], alpha: float, seed: int) -> list[dict]:
    """Sample a fixed-size epoch with language probability proportional to n_l**alpha."""
    if alpha == 1.0:
        return rows
    if alpha < 0:
        raise ValueError("language sampling alpha must be non-negative")

    grouped = {lang: [row for row in rows if row["lang"] == lang] for lang in LANGS}
    weights = {lang: len(grouped[lang]) ** alpha for lang in LANGS}
    total_weight = sum(weights.values())
    exact_counts = {lang: len(rows) * weights[lang] / total_weight for lang in LANGS}
    counts = {lang: int(exact_counts[lang]) for lang in LANGS}
    for lang in sorted(LANGS, key=lambda item: exact_counts[item] - counts[item], reverse=True):
        if sum(counts.values()) == len(rows):
            break
        counts[lang] += 1

    rng = random.Random(seed)
    sampled = []
    for lang in LANGS:
        sampled.extend(rng.choices(grouped[lang], k=counts[lang]))
    rng.shuffle(sampled)
    print(f"Language sampling alpha={alpha}: {counts}")
    return sampled


def make_collator(pad_id: int):
    def collate(features: list[dict]) -> dict:
        width = max(len(f["input_ids"]) for f in features)

        def pad(seq, value):
            return seq + [value] * (width - len(seq))

        return {
            "input_ids": torch.tensor([pad(f["input_ids"], pad_id) for f in features]),
            "labels": torch.tensor([pad(f["labels"], -100) for f in features]),
            "attention_mask": torch.tensor([pad([1] * len(f["input_ids"]), 0) for f in features]),
        }

    return collate


def load_model(path: str, load_in_4bit: bool = False):
    quantization = None
    if load_in_4bit:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    return AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": 0}, quantization_config=quantization
    )


def train(args, tokenizer, model, train_rows: list[dict], dev_rows: list[dict]) -> Path:
    def to_dataset(rows):
        return Dataset.from_list(
            [
                encode(
                    tokenizer,
                    r,
                    args.max_length,
                    prompt_style=args.prompt_style,
                    metadata_tags=args.metadata_tags,
                )
                for r in rows
            ]
        )

    model.config.use_cache = False
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=2 * args.lora_r,
            lora_dropout=0.05,
            target_modules=LORA_TARGETS,
            exclude_modules=r".*(vision_tower|multi_modal_projector).*",
        ),
    )
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        train_dataset=to_dataset(train_rows),
        eval_dataset=to_dataset(dev_rows),
        data_collator=make_collator(tokenizer.pad_token_id),
        args=TrainingArguments(
            output_dir=str(args.output_dir / "checkpoints"),
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            train_sampling_strategy="group_by_length",
            learning_rate=args.lr,
            num_train_epochs=args.epochs,
            lr_scheduler_type="cosine",
            warmup_steps=0.03,
            eval_strategy=args.eval_strategy,
            save_strategy=args.eval_strategy,
            eval_steps=args.save_steps,
            save_steps=args.save_steps,
            save_total_limit=args.save_total_limit,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            logging_steps=20,
            bf16=True,
            report_to="none",
            seed=args.seed,
            remove_unused_columns=False,
        ),
        callbacks=(
            [
                EarlyStoppingCallback(
                    early_stopping_patience=args.early_stopping_patience,
                    early_stopping_threshold=args.early_stopping_threshold,
                )
            ]
            if args.early_stopping_patience > 0
            else None
        ),
    )
    checkpoint_dir = args.output_dir / "checkpoints"
    trainer.train(
        resume_from_checkpoint=get_last_checkpoint(checkpoint_dir) if checkpoint_dir.exists() else None
    )
    adapter_dir = args.output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    return adapter_dir


@torch.no_grad()
def generate(args, tokenizer, model, rows: list[dict]) -> dict[str, str]:
    model.eval()
    model.config.use_cache = True
    tokenizer.padding_side = "left"
    target_words = {}
    if args.prompt_style == "targeted":
        grouped = defaultdict(list)
        lang_grouped = defaultdict(list)
        for train_row in load_split("train", tuple(args.langs)):
            word_count = len(train_row["answer"].split())
            grouped[(train_row["lang"], train_row["category"])].append(word_count)
            lang_grouped[train_row["lang"]].append(word_count)
        for key, values in grouped.items():
            target_words[key] = max(1, round(statistics.median(values) * args.length_scale))
        for lang, values in lang_grouped.items():
            target_words[(lang, None)] = max(1, round(statistics.median(values) * args.length_scale))

    prompts = {
        r["id"]: build_prompt(
            tokenizer,
            r,
            prompt_style=args.prompt_style,
            target_words=target_words.get(
                (r["lang"], r["category"]), target_words.get((r["lang"], None))
            ),
            metadata_tags=args.metadata_tags,
        )
        for r in rows
    }
    answers = {}
    cache_key = f"{args.predict_split}_{args.prompt_style}_{args.length_scale:g}"
    cache_path = args.output_dir / f"{cache_key}_generation_cache.jsonl"
    if args.resume_generation and cache_path.exists():
        with cache_path.open(encoding="utf-8") as f:
            for line in f:
                cached = json.loads(line)
                answers[cached["id"]] = cached["answer"]
        print(f"Resuming generation with {len(answers)} cached answers from {cache_path}")

    ordered = sorted(
        (r for r in rows if r["id"] not in answers),
        key=lambda r: len(prompts[r["id"]]),
        reverse=True,
    )

    for start in tqdm(range(0, len(ordered), args.gen_batch_size), desc="generate"):
        batch = ordered[start : start + args.gen_batch_size]
        enc = tokenizer(
            [prompts[r["id"]] for r in batch], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        output = model.generate(
            **enc,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
        )
        texts = tokenizer.batch_decode(output[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        batch_answers = {r["id"]: text.strip() for r, text in zip(batch, texts)}
        answers.update(batch_answers)
        if args.resume_generation:
            with cache_path.open("a", encoding="utf-8") as f:
                for row_id, answer in batch_answers.items():
                    f.write(json.dumps({"id": row_id, "answer": answer}, ensure_ascii=False) + "\n")
    return answers


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subtask", required=True, choices=["2A", "2B"])
    p.add_argument("--langs", nargs="+", default=list(LANGS), choices=LANGS)
    p.add_argument("--model", default="models/Qwen2.5-1.5B-Instruct")
    p.add_argument("--model-name", default=None, help="Value of the 'model' field in predictions.")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--load-in-4bit", action="store_true", help="QLoRA: load the base model in 4-bit NF4.")
    p.add_argument("--adapter", type=Path, default=None, help="Skip training and load this adapter.")
    p.add_argument("--zero-shot", action="store_true", help="Skip training and prompt the base model.")
    p.add_argument("--predict-split", default="dev_test")
    p.add_argument(
        "--prompt-style",
        choices=tuple(SYSTEM_PROMPTS),
        default="concise",
        help="Inference prompt policy. 'targeted' uses train-set language/category median answer lengths.",
    )
    p.add_argument(
        "--length-scale",
        type=float,
        default=1.0,
        help="Multiplier for the language/category target when --prompt-style targeted.",
    )
    p.add_argument(
        "--metadata-tags",
        action="store_true",
        help="Include region and category tags in addition to the language tag.",
    )
    p.add_argument(
        "--language-sampling-alpha",
        type=float,
        default=1.0,
        help="For 2B training, sample language l proportional to n_l**alpha; 0.5 boosts Assamese.",
    )
    p.add_argument(
        "--resume-generation",
        action="store_true",
        help="Cache each generated batch in the output directory and resume it after interruption.",
    )
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--gen-batch-size", type=int, default=32)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--eval-samples", type=int, default=500, help="Dev examples used for eval loss.")
    p.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help="Stop after this many full evaluations without eval-loss improvement; 0 disables it.",
    )
    p.add_argument(
        "--early-stopping-threshold",
        type=float,
        default=0.0,
        help="Minimum eval-loss improvement required to reset early-stopping patience.",
    )
    p.add_argument("--save-steps", type=int, default=200, help="Evaluate and checkpoint every N steps.")
    p.add_argument(
        "--save-total-limit",
        type=int,
        default=2,
        help="Maximum retained checkpoints; use the epoch ceiling for post-hoc BERTScore selection.",
    )
    p.add_argument(
        "--eval-strategy",
        choices=("steps", "epoch"),
        default="steps",
        help="Evaluate and save either every --save-steps updates or once per full epoch.",
    )
    p.add_argument("--limit", type=int, default=None, help="Use only N rows per split (for quick tests).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--train-only",
        action="store_true",
        help="Stop after training and saving adapters; skip answer generation.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    if args.subtask == "2B" and set(args.langs) != set(LANGS):
        raise SystemExit("2B must be trained on all four languages.")
    if args.subtask == "2A" and len(args.langs) != 1:
        raise SystemExit("2A trains one model per language; pass a single --langs value.")
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    def sample(rows, n):
        return rng.sample(rows, n) if n and n < len(rows) else rows

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

    adapter = args.adapter
    if adapter is None and not args.zero_shot:
        train_rows = sample(load_split("train", tuple(args.langs)), args.limit)
        if args.subtask == "2B":
            train_rows = resample_languages(train_rows, args.language_sampling_alpha, args.seed)
        dev_rows = sample(
            load_split("dev", tuple(args.langs)), min(args.eval_samples, args.limit or args.eval_samples)
        )
        adapter = train(args, tokenizer, load_model(args.model, args.load_in_4bit), train_rows, dev_rows)
        gc.collect()
        torch.cuda.empty_cache()

    if args.train_only:
        print(f"Training complete; adapter written to {adapter}")
        return

    model = load_model(args.model, args.load_in_4bit)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter)
        if not args.load_in_4bit:
            model = model.merge_and_unload()

    test_rows = sample(load_split(args.predict_split, tuple(args.langs)), args.limit)
    answers = generate(args, tokenizer, model, test_rows)

    model_name = args.model_name or f"{Path(args.model).name}-lora-{args.subtask}"
    if args.subtask == "2A":
        model_name += f"-{args.langs[0]}"
    predictions = [
        {
            "id": r["id"],
            "subtask": args.subtask,
            "lang": r["lang"],
            "answer": answers[r["id"]],
            "model": model_name,
        }
        for r in test_rows
    ]
    write_jsonl(predictions, args.output_dir / "predictions.jsonl")
    print(f"Wrote {len(predictions)} predictions to {args.output_dir / 'predictions.jsonl'}")


if __name__ == "__main__":
    main()
