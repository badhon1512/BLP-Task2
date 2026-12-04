"""Train and analyze a sparse mixture of LoRA experts for BLP Task 2B."""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
import train_lora as dense
from datasets import Dataset
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from blp27.data import LANGS, load_split, write_jsonl
from blp27.moe_lora import (
    MoELoraModel,
    inject_moe_lora,
    iter_moe_layers,
    load_moe_adapter,
    router_aux_loss,
    save_moe_adapter,
    summarize_routes,
    trainable_parameter_summary,
)


class MoETrainer(Trainer):
    def __init__(self, *args, router_aux_coefficient: float, moe_config: dict, **kwargs):
        super().__init__(*args, **kwargs)
        self.router_aux_coefficient = router_aux_coefficient
        self.moe_config = moe_config

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        del num_items_in_batch
        outputs = model(**inputs)
        task_loss = outputs["loss"] if isinstance(outputs, dict) else outputs.loss
        loss = task_loss + self.router_aux_coefficient * router_aux_loss(model)
        return (loss, outputs) if return_outputs else loss

    def _save(self, output_dir=None, state_dict=None):
        super()._save(output_dir=output_dir, state_dict=state_dict)
        target = Path(output_dir or self.args.output_dir)
        (target / "moe_config.json").write_text(json.dumps(self.moe_config, indent=2), encoding="utf-8")


def make_moe_config(args) -> dict:
    return {
        "format_version": 1,
        "base_model": args.model,
        "target_modules": dense.LORA_TARGETS,
        "rank": args.expert_rank,
        "shared_rank": args.shared_rank,
        "num_experts": args.num_experts,
        "top_k": args.top_k,
        "alpha": args.lora_alpha,
        "dropout": args.lora_dropout,
        "router_temperature": args.router_temperature,
        "router_aux_coefficient": args.router_aux_coefficient,
    }


def build_moe_model(base_model, config: dict) -> MoELoraModel:
    base_model.config.use_cache = False
    base_model.enable_input_require_grads()
    replaced = inject_moe_lora(
        base_model,
        config["target_modules"],
        rank=config["rank"],
        shared_rank=config["shared_rank"],
        num_experts=config["num_experts"],
        top_k=config["top_k"],
        alpha=config["alpha"],
        dropout=config["dropout"],
        router_temperature=config["router_temperature"],
    )
    model = MoELoraModel(base_model)
    summary = trainable_parameter_summary(model)
    print(
        f"Injected {len(replaced)} MoE-LoRA layers; "
        f"trainable={summary['trainable']:,}/{summary['total']:,} ({summary['percent']:.3f}%)"
    )
    return model


def encoded_dataset(tokenizer, rows: list[dict], args) -> Dataset:
    return Dataset.from_list(
        [
            dense.encode(
                tokenizer,
                row,
                args.max_length,
                prompt_style=args.prompt_style,
                metadata_tags=args.metadata_tags,
            )
            for row in rows
        ]
    )


def train(args, tokenizer, train_rows: list[dict], dev_rows: list[dict]) -> Path:
    config = make_moe_config(args)
    model = build_moe_model(dense.load_model(args.model, args.load_in_4bit), config)
    callbacks = None
    if args.early_stopping_patience > 0:
        callbacks = [
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=args.early_stopping_threshold,
            )
        ]

    trainer = MoETrainer(
        model=model,
        train_dataset=encoded_dataset(tokenizer, train_rows, args),
        eval_dataset=encoded_dataset(tokenizer, dev_rows, args),
        data_collator=dense.make_collator(tokenizer.pad_token_id),
        router_aux_coefficient=args.router_aux_coefficient,
        moe_config=config,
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
            label_names=["labels"],
        ),
        callbacks=callbacks,
    )
    checkpoint_dir = args.output_dir / "checkpoints"
    trainer.train(
        resume_from_checkpoint=get_last_checkpoint(checkpoint_dir) if checkpoint_dir.exists() else None
    )
    adapter_dir = args.output_dir / "adapter"
    save_moe_adapter(model, adapter_dir, config)
    print(f"Saved MoE-LoRA adapter to {adapter_dir}")
    return adapter_dir


def load_adapter_model(args, adapter: Path) -> MoELoraModel:
    config_path = adapter / "moe_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    args.num_experts = config["num_experts"]
    model = build_moe_model(dense.load_model(config["base_model"], args.load_in_4bit), config)
    load_moe_adapter(model, adapter)
    return model


def routing_sample(rows: list[dict], per_language: int, seed: int) -> list[dict]:
    if per_language <= 0:
        return rows
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["lang"]].append(row)
    selected = []
    for lang in LANGS:
        values = grouped[lang]
        selected.extend(rng.sample(values, min(per_language, len(values))))
    return selected


@torch.no_grad()
def analyze_routes(args, tokenizer, model: MoELoraModel, rows: list[dict]):
    model.eval()
    model.config.use_cache = False
    tokenizer.padding_side = "right"
    layers = list(iter_moe_layers(model))
    for _, module in layers:
        module.capture_routes = True

    records = []
    for start in range(0, len(rows), args.analysis_batch_size):
        batch = rows[start : start + args.analysis_batch_size]
        prompts = [
            dense.build_prompt(
                tokenizer,
                row,
                prompt_style=args.prompt_style,
                metadata_tags=args.metadata_tags,
            )
            for row in batch
        ]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(
            model.device
        )
        outputs = model(**encoded, use_cache=False)
        del outputs
        mask = encoded["attention_mask"].float()
        probability_sums = torch.zeros(len(batch), args.num_experts, device=model.device)
        selection_sums = torch.zeros_like(probability_sums)
        current_batch_size = len(batch)
        layer_probability_sums = defaultdict(
            lambda batch_size=current_batch_size: torch.zeros(
                batch_size, args.num_experts, device=model.device
            )
        )
        layer_counts = defaultdict(int)
        module_count = 0
        for name, module in layers:
            if module.last_router_probs is None:
                continue
            module_mask = mask[..., None]
            denominator = module_mask.sum(dim=1).clamp_min(1)
            probabilities = (module.last_router_probs * module_mask).sum(dim=1) / denominator
            selections = (module.last_router_mask * module_mask).sum(dim=1) / denominator
            probability_sums += probabilities
            selection_sums += selections
            match = re.search(r"\.layers\.(\d+)\.", name)
            layer = match.group(1) if match else "other"
            layer_probability_sums[layer] += probabilities
            layer_counts[layer] += 1
            module_count += 1

        probabilities = probability_sums / max(module_count, 1)
        selections = selection_sums / max(module_count, 1)
        entropy = -(probabilities * probabilities.clamp_min(1e-9).log()).sum(dim=-1)
        for index, row in enumerate(batch):
            records.append(
                {
                    "id": row["id"],
                    "lang": row["lang"],
                    "region": row["region"],
                    "category": row["category"],
                    "expert_probabilities": probabilities[index].cpu().tolist(),
                    "expert_selection_rates": selections[index].cpu().tolist(),
                    "dominant_expert": int(probabilities[index].argmax()),
                    "router_entropy": float(entropy[index]),
                    "layer_expert_probabilities": {
                        layer: (values[index] / layer_counts[layer]).cpu().tolist()
                        for layer, values in sorted(
                            layer_probability_sums.items(),
                            key=lambda item: int(item[0]) if item[0].isdigit() else 10**9,
                        )
                    },
                }
            )
        if start % (10 * args.analysis_batch_size) == 0:
            print(f"Routing analysis: {min(start + len(batch), len(rows))}/{len(rows)}")

    for _, module in layers:
        module.capture_routes = False
    write_jsonl(records, args.output_dir / "routing_records.jsonl")
    summary = summarize_routes(records)
    summary["n"] = len(records)
    summary["num_experts"] = args.num_experts
    (args.output_dir / "routing_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote routing analysis for {len(records)} examples")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="google/gemma-3-4b-it")
    parser.add_argument("--model-name", default="Gemma-3-4B-it-MoE-LoRA-2B")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--predict-split", default="dev")
    parser.add_argument("--prompt-style", choices=tuple(dense.SYSTEM_PROMPTS), default="complete")
    parser.add_argument("--length-scale", type=float, default=1.0)
    parser.add_argument("--metadata-tags", action="store_true")
    parser.add_argument("--language-sampling-alpha", type=float, default=0.5)
    parser.add_argument("--resume-generation", action="store_true")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--epochs", type=float, default=7)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--gen-batch-size", type=int, default=16)
    parser.add_argument("--expert-rank", type=int, default=8)
    parser.add_argument("--shared-rank", type=int, default=8)
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--router-temperature", type=float, default=1.0)
    parser.add_argument("--router-aux-coefficient", type=float, default=0.01)
    parser.add_argument("--eval-samples", type=int, default=0)
    parser.add_argument("--eval-strategy", choices=("steps", "epoch"), default="epoch")
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--save-total-limit", type=int, default=7)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--early-stopping-threshold", type=float, default=0.001)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--skip-routing-analysis", action="store_true")
    parser.add_argument("--routing-analysis-per-language", type=int, default=500)
    parser.add_argument("--analysis-batch-size", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    if not 1 <= args.top_k <= args.num_experts:
        raise SystemExit("--top-k must be between 1 and --num-experts")
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    def sample(rows, count):
        return rng.sample(rows, count) if count and count < len(rows) else rows

    tokenizer = dense.AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

    adapter = args.adapter
    if adapter is None:
        train_rows = sample(load_split("train", tuple(LANGS)), args.limit)
        train_rows = dense.resample_languages(train_rows, args.language_sampling_alpha, args.seed)
        dev_all = load_split("dev", tuple(LANGS))
        dev_rows = sample(dev_all, args.eval_samples)
        adapter = train(args, tokenizer, train_rows, dev_rows)
        gc.collect()
        torch.cuda.empty_cache()

    if args.train_only:
        print(f"Training complete; adapter written to {adapter}")
        return

    model = load_adapter_model(args, adapter)
    prediction_rows = sample(load_split(args.predict_split, tuple(LANGS)), args.limit)
    if not args.skip_routing_analysis:
        analysis_rows = routing_sample(prediction_rows, args.routing_analysis_per_language, args.seed)
        analyze_routes(args, tokenizer, model, analysis_rows)

    answers = dense.generate(args, tokenizer, model, prediction_rows)
    predictions = [
        {
            "id": row["id"],
            "subtask": "2B",
            "lang": row["lang"],
            "answer": answers[row["id"]],
            "model": args.model_name,
        }
        for row in prediction_rows
    ]
    write_jsonl(predictions, args.output_dir / "predictions.jsonl")
    print(f"Wrote {len(predictions)} predictions to {args.output_dir / 'predictions.jsonl'}")


if __name__ == "__main__":
    main()
