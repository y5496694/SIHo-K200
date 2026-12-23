"""Real KL1 masked multihead attention and CNN correctness, after symbolic tracing."""
import torch
from torch import nn
import torch.nn.functional as F

from k200.graph import compile_module
from k200.resident import Device


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(64, 64)
        self.out = nn.Linear(64, 64)
        self.norm = nn.LayerNorm(64)

    def forward(self, x, mask):
        y = self.norm(x)
        q = self.q(y)
        t = F.scaled_dot_product_attention(q, y, y, attn_mask=mask)
        return self.out(t) + x, q @ y.transpose(-1, -2)


def compare(d, model, *inputs):
    model.eval()
    graph = compile_module(model, d)
    actual = graph(*inputs)
    expected = model(*inputs)
    if isinstance(expected, torch.Tensor):
        actual, expected = (actual,), (expected,)
    for a,b in zip(actual,expected, strict=True):
        rel = (a-b).norm()/b.norm().clamp_min(1e-8)
        print(type(model).__name__, tuple(b.shape), 'relative L2', rel.item())
        assert rel < .001


torch.set_num_threads(1)
torch.manual_seed(123)
with torch.no_grad(), Device(0) as d:
    compare(d, Heads(), torch.randn(2,4,37,64), torch.full((37,37),-1e4).triu(1))
    compare(d, nn.Sequential(nn.Conv2d(4,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),
                             nn.Flatten(),nn.Linear(2048,32)), torch.randn(2,4,8,8))
