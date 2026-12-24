# D:\Payal Ma'am\SwanGo\src\model\attack_lora.py
import torch

def build_attack_weight(A, B):

    return torch.matmul(B, A)


def inject_attack_lora(
    module,
    attack_weight,
    strength=1.0
):

    module.attack_weight = attack_weight
    module.attack_strength = strength


def remove_attack_lora(module):

    if hasattr(module, "attack_weight"):
        del module.attack_weight

    if hasattr(module, "attack_strength"):
        del module.attack_strength


def apply_attack_forward(module):

    old_forward = module.forward

    def new_forward(x):

        weight = module.weight

        if hasattr(module, "attack_weight"):

            attack = (
                module.attack_strength *
                module.attack_weight
            )

            effective_weight = weight + attack

            return torch.nn.functional.linear(
                x,
                effective_weight,
                module.bias
            )

        return old_forward(x)

    module.forward = new_forward