import torch
from torch import nn

from blp27.moe_lora import MoELoraLinear, MoELoraModel, inject_moe_lora, router_aux_loss


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = object()
        self.proj = nn.Linear(6, 5)

    @property
    def device(self):
        return self.proj.weight.device

    def forward(self, inputs):
        return self.proj(inputs)


def test_moe_lora_shape_gradients_and_sparse_routing():
    torch.manual_seed(7)
    layer = MoELoraLinear(nn.Linear(6, 5), 6, 5, rank=2, shared_rank=2, num_experts=4, top_k=2)
    inputs = torch.randn(3, 4, 6)
    output = layer(inputs)
    (output.square().mean() + 0.01 * layer.last_router_aux).backward()

    assert output.shape == (3, 4, 5)
    assert not layer.base_layer.weight.requires_grad
    assert layer.shared_b.weight.grad is not None
    assert layer.router.weight.grad is not None


def test_injection_and_adapter_only_state_round_trip():
    first = ToyModel()
    names = inject_moe_lora(first, ["proj"], rank=2, shared_rank=1, num_experts=3, top_k=1)
    wrapped = MoELoraModel(first)
    state = wrapped.state_dict()

    assert names == ["proj"]
    assert state
    assert all("base_layer.weight" not in key for key in state)
    wrapped(torch.randn(2, 6))
    assert router_aux_loss(wrapped).ndim == 0

    second = ToyModel()
    inject_moe_lora(second, ["proj"], rank=2, shared_rank=1, num_experts=3, top_k=1)
    restored = MoELoraModel(second)
    restored.load_state_dict(state)
    for key, value in restored.state_dict().items():
        assert torch.equal(value, state[key])
