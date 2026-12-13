"""LoRA (Low-Rank Adaptation), from scratch.

Fine-tuning all weights of a 7B model needs ~100GB of GPU memory for gradients and
optimizer state. LoRA freezes the original weight W and learns a low-rank update:

    W' = W + (alpha / r) * B @ A        A: (r x in), B: (out x r), r << in, out

Only A and B are trained, typically <1% of the parameters. B starts at zero, so
training starts *exactly* from the base model. After training you can merge
B @ A into W, so inference costs nothing extra.

QLoRA = the same thing, with the frozen W stored in 4-bit (see quantize.py), which is
how people fine-tune 7-70B models on a single consumer GPU.

This file mirrors what the `peft` library does, so you know what `sft.py` is doing.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False  # frozen
        self.r, self.scale = r, alpha / r
        dev, dtype = base.weight.device, base.weight.dtype
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=dtype))
        self.B = nn.Parameter(
            torch.zeros(base.out_features, r, device=dev, dtype=dtype)
        )  # zero => no-op at start
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)
        self.merged = False

    def forward(self, x):
        out = self.base(x)
        if not self.merged:
            out = out + (self.drop(x) @ self.A.T @ self.B.T) * self.scale
        return out

    @torch.no_grad()
    def merge(self) -> None:
        """Fold the adapter into the base weight for zero-overhead inference."""
        if not self.merged:
            self.base.weight += (self.B @ self.A) * self.scale
            self.merged = True


def apply_lora(
    model: nn.Module, target: tuple[str, ...] = ("qkv", "proj"), r: int = 8, alpha: int = 16
) -> nn.Module:
    """Replace every nn.Linear whose name ends with one of `target` by a LoRALinear,
    and freeze everything else. Returns the model (modified in place)."""
    for p in model.parameters():
        p.requires_grad = False
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in target:
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha))
    return model


def trainable_report(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "trainable_pct": round(100 * trainable / total, 3)}


def merge_all(model: nn.Module) -> nn.Module:
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.merge()
    return model
