import torch

from src.model.attack_lora import build_attack_weight

A = torch.randn(
    8,
    3584
)

B = torch.randn(
    3584,
    8
)

weight = build_attack_weight(
    A,
    B
)

print(weight.shape)