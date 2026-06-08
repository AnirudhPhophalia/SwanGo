def get_attack_strength(
    current_epoch: int,
    max_epochs: int
):
    return min(
        current_epoch / max_epochs,
        1.0
    )