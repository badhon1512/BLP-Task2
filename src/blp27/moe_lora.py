"""Sparse mixtures of low-rank adapters for decoder language models."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ADAPTER_MARKERS = (
    ".shared_a.",
    ".shared_b.",
    ".expert_a.",
    ".expert_b.",
    ".router.",
)


class MoELoraLinear(nn.Module):
    """Frozen linear layer plus a shared LoRA and top-k routed LoRA experts."""

    def __init__(
        self,
        base_layer: nn.Module,
        in_features: int,
        out_features: int,
        rank: int = 8,
        shared_rank: int = 8,
        num_experts: int = 4,
        top_k: int = 2,
        alpha: float = 16.0,
        dropout: float = 0.05,
        router_temperature: float = 1.0,
    ):
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        if rank <= 0 or shared_rank < 0:
            raise ValueError("rank must be positive and shared_rank non-negative")

        self.base_layer = base_layer
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.shared_rank = shared_rank
        self.num_experts = num_experts
        self.top_k = top_k
        self.scaling = alpha / rank
        self.shared_scaling = alpha / max(shared_rank, 1)
        self.router_temperature = router_temperature
        self.dropout = nn.Dropout(dropout)
        self.capture_routes = False
        self.last_router_probs: torch.Tensor | None = None
        self.last_router_mask: torch.Tensor | None = None
        self.last_router_aux: torch.Tensor | None = None

        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False

        dtype = _adapter_dtype(base_layer)
        if shared_rank:
            self.shared_a = nn.Linear(in_features, shared_rank, bias=False, dtype=dtype)
            self.shared_b = nn.Linear(shared_rank, out_features, bias=False, dtype=dtype)
        else:
            self.shared_a = None
            self.shared_b = None
        self.expert_a = nn.ModuleList(
            nn.Linear(in_features, rank, bias=False, dtype=dtype) for _ in range(num_experts)
        )
        self.expert_b = nn.ModuleList(
            nn.Linear(rank, out_features, bias=False, dtype=dtype) for _ in range(num_experts)
        )
        self.router = nn.Linear(in_features, num_experts, bias=False, dtype=dtype)
        self.reset_parameters()

    def reset_parameters(self):
        if self.shared_a is not None:
            nn.init.kaiming_uniform_(self.shared_a.weight, a=math.sqrt(5))
            nn.init.zeros_(self.shared_b.weight)
        for expert_a, expert_b in zip(self.expert_a, self.expert_b):
            nn.init.kaiming_uniform_(expert_a.weight, a=math.sqrt(5))
            nn.init.zeros_(expert_b.weight)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.01)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base_layer(inputs)
        dropped = self.dropout(inputs)
        output = base_output

        if self.shared_a is not None:
            shared = self.shared_b(self.shared_a(dropped)) * self.shared_scaling
            output = output + shared.to(base_output.dtype)

        router_logits = self.router(inputs.to(self.router.weight.dtype)).float()
        router_probs = F.softmax(router_logits / self.router_temperature, dim=-1)
        top_indices = router_probs.topk(self.top_k, dim=-1).indices
        router_mask = torch.zeros_like(router_probs).scatter_(-1, top_indices, 1.0)
        gates = router_probs * router_mask
        gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        for index, (expert_a, expert_b) in enumerate(zip(self.expert_a, self.expert_b)):
            expert_output = expert_b(expert_a(dropped)) * self.scaling
            output = output + expert_output.to(base_output.dtype) * gates[..., index : index + 1].to(
                base_output.dtype
            )

        reduce_dims = tuple(range(router_probs.ndim - 1))
        importance = router_probs.mean(dim=reduce_dims)
        load = router_mask.mean(dim=reduce_dims).detach()
        self.last_router_aux = self.num_experts * torch.sum(importance * load)
        if self.capture_routes:
            self.last_router_probs = router_probs.detach()
            self.last_router_mask = router_mask.detach()
        else:
            self.last_router_probs = None
            self.last_router_mask = None
        return output


def _adapter_dtype(layer: nn.Module) -> torch.dtype:
    weight = getattr(layer, "weight", None)
    dtype = getattr(weight, "dtype", torch.bfloat16)
    return dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16


def _linear_dimensions(layer: nn.Module) -> tuple[int, int] | None:
    in_features = getattr(layer, "in_features", None)
    out_features = getattr(layer, "out_features", None)
    if in_features is None or out_features is None:
        return None
    return int(in_features), int(out_features)


def inject_moe_lora(
    model: nn.Module,
    target_modules: tuple[str, ...] | list[str],
    *,
    rank: int = 8,
    shared_rank: int = 8,
    num_experts: int = 4,
    top_k: int = 2,
    alpha: float = 16.0,
    dropout: float = 0.05,
    router_temperature: float = 1.0,
    exclude_pattern: str = r"(vision_tower|multi_modal_projector)",
) -> list[str]:
    """Replace matching linear modules in-place and return their original names."""

    for parameter in model.parameters():
        parameter.requires_grad = False

    excluded = re.compile(exclude_pattern)
    targets = set(target_modules)
    replacements = []
    for name, module in list(model.named_modules()):
        if isinstance(module, MoELoraLinear) or excluded.search(name):
            continue
        if name.rsplit(".", 1)[-1] not in targets:
            continue
        dimensions = _linear_dimensions(module)
        if dimensions is None:
            continue
        replacements.append((name, module, dimensions))

    for name, module, (in_features, out_features) in replacements:
        if "." in name:
            parent_name, child_name = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
        else:
            parent, child_name = model, name
        wrapped = MoELoraLinear(
            module,
            in_features,
            out_features,
            rank=rank,
            shared_rank=shared_rank,
            num_experts=num_experts,
            top_k=top_k,
            alpha=alpha,
            dropout=dropout,
            router_temperature=router_temperature,
        )
        device = next(module.parameters()).device
        if wrapped.shared_a is not None:
            wrapped.shared_a.to(device)
            wrapped.shared_b.to(device)
        wrapped.expert_a.to(device)
        wrapped.expert_b.to(device)
        wrapped.router.to(device)
        setattr(parent, child_name, wrapped)

    if not replacements:
        raise ValueError(f"No modules matched targets: {sorted(targets)}")
    return [name for name, _, _ in replacements]


def iter_moe_layers(model: nn.Module):
    for name, module in model.named_modules():
        if isinstance(module, MoELoraLinear):
            yield name, module


class MoELoraModel(nn.Module):
    """Trainer-compatible wrapper that checkpoints only MoE-LoRA parameters."""

    accepts_loss_kwargs = False
    _keys_to_ignore_on_save = None

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.generation_config = getattr(base_model, "generation_config", None)

    @property
    def device(self):
        return self.base_model.device

    def forward(self, *args, **kwargs):
        kwargs.pop("num_items_in_batch", None)
        return self.base_model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self.base_model.generate(*args, **kwargs)

    def gradient_checkpointing_enable(self, *args, **kwargs):
        return self.base_model.gradient_checkpointing_enable(*args, **kwargs)

    def gradient_checkpointing_disable(self):
        return self.base_model.gradient_checkpointing_disable()

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        complete = super().state_dict()
        return {
            key: value
            for key, value in complete.items()
            if any(marker in f".{key.lower()}" for marker in ADAPTER_MARKERS)
        }

    def state_dict(self, *args, **kwargs):
        del args, kwargs
        return self.adapter_state_dict()

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        del strict
        return super().load_state_dict(state_dict, strict=False, assign=assign)


def router_aux_loss(model: nn.Module) -> torch.Tensor:
    losses = [module.last_router_aux for _, module in iter_moe_layers(model)]
    losses = [loss for loss in losses if loss is not None]
    if not losses:
        raise RuntimeError("No router auxiliary losses were produced")
    return torch.stack(losses).mean()


def trainable_parameter_summary(model: nn.Module) -> dict[str, int | float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": total, "trainable": trainable, "percent": 100 * trainable / total}


def save_moe_adapter(model: MoELoraModel, path: Path, config: dict):
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().contiguous() for key, value in model.adapter_state_dict().items()}
    save_file(state, path / "moe_adapter.safetensors")
    (path / "moe_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def load_moe_adapter(model: MoELoraModel, path: Path):
    from safetensors.torch import load_file

    weight_path = path / "moe_adapter.safetensors"
    if not weight_path.exists():
        weight_path = path / "model.safetensors"
    if not weight_path.exists():
        raise FileNotFoundError(f"No MoE-LoRA weights found in {path}")
    state = load_file(weight_path)
    result = model.load_state_dict(state, strict=False)
    unexpected = [key for key in result.unexpected_keys if "base_model" not in key]
    if unexpected:
        raise RuntimeError(f"Unexpected MoE adapter keys: {unexpected}")


def summarize_routes(records: list[dict]) -> dict:
    """Aggregate per-example routing records by language and category."""

    groups = {"language": defaultdict(list), "category": defaultdict(list)}
    for record in records:
        groups["language"][record["lang"]].append(record["expert_probabilities"])
        groups["category"][record["category"]].append(record["expert_probabilities"])

    summary = {}
    for group_name, values in groups.items():
        summary[group_name] = {}
        for key, distributions in values.items():
            tensor = torch.tensor(distributions, dtype=torch.float32)
            summary[group_name][key] = {
                "n": len(distributions),
                "mean_expert_probabilities": tensor.mean(dim=0).tolist(),
                "dominant_expert": int(tensor.mean(dim=0).argmax()),
            }
    return summary
