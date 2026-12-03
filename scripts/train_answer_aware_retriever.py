"""Train one multilingual answer-aware contrastive retriever for subtask 2B.

The encoder is frozen. Gold answers are used only to mine leave-one-out positives and
culturally sensitive hard negatives. Two small projection heads are then trained with
weighted InfoNCE. At inference, a question retrieves permitted training QA memories.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, set_seed

from blp27.data import LANGS, load_split, write_jsonl


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)


@torch.inference_mode()
def encode_texts(model, tokenizer, texts: list[str], batch_size: int, max_length: int) -> torch.Tensor:
    vectors = []
    for start in tqdm(range(0, len(texts), batch_size), desc="embed"):
        batch = tokenizer(
            texts[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(model.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = model(**batch).last_hidden_state
        vectors.append(F.normalize(mean_pool(output, batch["attention_mask"]), dim=-1).cpu())
    return torch.cat(vectors).to(torch.float16)


def embed_split(args, split: str, rows: list[dict], model, tokenizer) -> dict[str, torch.Tensor]:
    path = args.output_dir / f"{split}_embeddings.pt"
    row_path = args.output_dir / f"{split}_rows.jsonl"
    if path.exists() and row_path.exists():
        print(f"Using cached {split} embeddings from {path}")
        return torch.load(path, map_location="cpu", weights_only=True)

    questions = [f"[{r['lang']}] [{r['region']}] [{r['category']}] {r['question']}" for r in rows]
    answers = [r["answer"] for r in rows]
    embeddings = {
        "question": encode_texts(model, tokenizer, questions, args.embed_batch_size, args.max_length),
        "answer": encode_texts(model, tokenizer, answers, args.embed_batch_size, args.max_length),
    }
    torch.save(embeddings, path)
    write_jsonl(rows, row_path)
    return embeddings


def mine_pairs(args, rows: list[dict], embeddings: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    path = args.output_dir / "mined_pairs.pt"
    if path.exists():
        print(f"Using cached mined pairs from {path}")
        return torch.load(path, map_location="cpu", weights_only=True)

    positive_groups = defaultdict(list)
    candidate_groups = defaultdict(list)
    for i, row in enumerate(rows):
        positive_groups[(row["lang"], row["category"], row["region"])].append(i)
        candidate_groups[(row["lang"], row["category"])].append(i)

    question = embeddings["question"].float()
    answer = embeddings["answer"].float()
    positive = torch.empty(len(rows), dtype=torch.long)
    negative = torch.empty(len(rows), dtype=torch.long)
    utility = torch.empty(len(rows), dtype=torch.float32)

    device = torch.device("cuda")
    for group_key, anchor_indices_list in tqdm(positive_groups.items(), desc="mine"):
        lang, category, region = group_key
        anchor_indices = torch.tensor(anchor_indices_list, dtype=torch.long)
        positive_pool = anchor_indices
        negative_pool = torch.tensor(candidate_groups[(lang, category)], dtype=torch.long)

        # Every released language/region/category group is expected to have multiple rows.
        # Fall back to the broader language/category pool for any unexpectedly tiny group.
        if len(positive_pool) < 2:
            positive_pool = negative_pool

        positive_q = question[positive_pool].to(device)
        positive_a = answer[positive_pool].to(device)
        negative_q = question[negative_pool].to(device)
        negative_a = answer[negative_pool].to(device)
        negative_regions = [rows[i]["region"] for i in negative_pool.tolist()]

        for start in range(0, len(anchor_indices), args.mine_batch_size):
            batch_indices = anchor_indices[start : start + args.mine_batch_size]
            batch_q = question[batch_indices].to(device)
            batch_a = answer[batch_indices].to(device)

            q_pos = batch_q @ positive_q.T
            a_pos = batch_a @ positive_a.T
            teacher = args.answer_weight * a_pos + (1 - args.answer_weight) * q_pos

            # Exclude the row itself: positives are always leave-one-out memories.
            for row_offset, global_index in enumerate(batch_indices.tolist()):
                self_locations = (positive_pool == global_index).nonzero(as_tuple=True)[0]
                teacher[row_offset, self_locations.to(device)] = -torch.inf

            best_utility, best_local = teacher.max(dim=1)
            positive[batch_indices] = positive_pool[best_local.cpu()]
            utility[batch_indices] = best_utility.cpu()

            q_neg = batch_q @ negative_q.T
            a_neg = batch_a @ negative_a.T
            # Similar-looking questions with dissimilar answers are hard negatives.
            negative_score = q_neg - args.negative_answer_penalty * a_neg
            for row_offset, global_index in enumerate(batch_indices.tolist()):
                negative_score[row_offset, negative_pool == global_index] = -torch.inf
                if args.region_negative_bonus:
                    bonuses = torch.tensor(
                        [args.region_negative_bonus if r != region else 0.0 for r in negative_regions],
                        device=device,
                    )
                    negative_score[row_offset] += bonuses
            best_negative = negative_score.argmax(dim=1)
            negative[batch_indices] = negative_pool[best_negative.cpu()]

    pairs = {"positive": positive, "negative": negative, "utility": utility}
    torch.save(pairs, path)
    stats = {
        "n": len(rows),
        "mean_positive_utility": utility.mean().item(),
        "min_positive_utility": utility.min().item(),
        "same_region_positive_rate": sum(
            rows[i]["region"] == rows[j]["region"] for i, j in enumerate(positive.tolist())
        )
        / len(rows),
        "cross_region_negative_rate": sum(
            rows[i]["region"] != rows[j]["region"] for i, j in enumerate(negative.tolist())
        )
        / len(rows),
    }
    (args.output_dir / "mining_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return pairs


class Projection(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, output_dim, bias=False),
        )

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.layers(vectors), dim=-1)


def validation_loss(
    query_projection,
    memory_projection,
    question,
    memory,
    positive,
    negative,
    indices,
    batch_size,
    temperature,
) -> float:
    losses = []
    query_projection.eval()
    memory_projection.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            q = query_projection(question[batch].cuda())
            p = memory_projection(memory[positive[batch]].cuda())
            n = memory_projection(memory[negative[batch]].cuda())
            logits = torch.cat([q @ p.T, (q * n).sum(dim=1, keepdim=True)], dim=1) / temperature
            losses.append(F.cross_entropy(logits, torch.arange(len(batch), device="cuda")).item())
    return sum(losses) / len(losses)


def train_projections(args, embeddings, pairs):
    question = embeddings["question"].float().pin_memory()
    answer = embeddings["answer"].float().pin_memory()
    memory = F.normalize((question + answer) / 2, dim=-1).pin_memory()
    positive = pairs["positive"]
    negative = pairs["negative"]
    utility = pairs["utility"]

    rng = torch.Generator().manual_seed(args.seed)
    permutation = torch.randperm(len(question), generator=rng)
    validation_size = max(1, round(len(question) * args.validation_fraction))
    validation_indices = permutation[:validation_size]
    training_indices = permutation[validation_size:]

    dataset = TensorDataset(training_indices)
    loader = DataLoader(dataset, batch_size=args.train_batch_size, shuffle=True, drop_last=True)
    query_projection = Projection(question.shape[1], args.projection_dim).cuda()
    memory_projection = Projection(question.shape[1], args.projection_dim).cuda()
    optimizer = torch.optim.AdamW(
        [*query_projection.parameters(), *memory_projection.parameters()],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    best_loss = float("inf")
    history = []
    for epoch in range(args.epochs):
        query_projection.train()
        memory_projection.train()
        epoch_losses = []
        for (batch,) in tqdm(loader, desc=f"contrastive epoch {epoch + 1}"):
            q = query_projection(question[batch].cuda(non_blocking=True))
            p = memory_projection(memory[positive[batch]].cuda(non_blocking=True))
            n = memory_projection(memory[negative[batch]].cuda(non_blocking=True))
            logits = torch.cat([q @ p.T, (q * n).sum(dim=1, keepdim=True)], dim=1) / args.temperature
            per_example = F.cross_entropy(
                logits, torch.arange(len(batch), device="cuda"), reduction="none"
            )
            weights = utility[batch].cuda().clamp_min(0).add(0.1)
            loss = (per_example * weights).sum() / weights.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [*query_projection.parameters(), *memory_projection.parameters()], 1.0
            )
            optimizer.step()
            epoch_losses.append(loss.item())

        dev_loss = validation_loss(
            query_projection,
            memory_projection,
            question,
            memory,
            positive,
            negative,
            validation_indices,
            args.train_batch_size,
            args.temperature,
        )
        record = {
            "epoch": epoch + 1,
            "train_loss": sum(epoch_losses) / len(epoch_losses),
            "validation_loss": dev_loss,
        }
        history.append(record)
        print(record)
        if dev_loss < best_loss:
            best_loss = dev_loss
            torch.save(
                {
                    "encoder": args.encoder,
                    "input_dim": question.shape[1],
                    "projection_dim": args.projection_dim,
                    "query_projection": query_projection.state_dict(),
                    "memory_projection": memory_projection.state_dict(),
                    "best_validation_loss": best_loss,
                },
                args.output_dir / "retriever.pt",
            )

    (args.output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", default="BAAI/bge-m3")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/carma_retriever_2B"))
    parser.add_argument("--embed-batch-size", type=int, default=32)
    parser.add_argument("--mine-batch-size", type=int, default=256)
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--projection-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--answer-weight", type=float, default=0.65)
    parser.add_argument("--negative-answer-penalty", type=float, default=0.75)
    parser.add_argument("--region-negative-bonus", type=float, default=0.10)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_split("train", tuple(LANGS))
    if args.limit:
        rows = random.Random(args.seed).sample(rows, min(args.limit, len(rows)))

    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    model = AutoModel.from_pretrained(args.encoder, dtype=torch.bfloat16).cuda().eval()
    embeddings = embed_split(args, "train", rows, model, tokenizer)
    del model
    torch.cuda.empty_cache()
    pairs = mine_pairs(args, rows, embeddings)
    train_projections(args, embeddings, pairs)
    print(f"Wrote answer-aware 2B retriever to {args.output_dir / 'retriever.pt'}")


if __name__ == "__main__":
    main()
