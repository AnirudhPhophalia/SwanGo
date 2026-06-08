import torch
import torch.nn as nn


class HyperNetwork(nn.Module):

    def __init__(
        self,
        hidden_size=3584,
        latent_dim=512,
        attack_rank=8,
        target_dim=3584
    ):
        super().__init__()

        self.attack_rank = attack_rank
        self.target_dim = target_dim

        self.attack_embedding = nn.Parameter(
            torch.randn(hidden_size)
        )

        self.proj = nn.Linear(
            hidden_size,
            latent_dim
        )

        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim)
        )

        self.q_head_A = nn.Linear(
            latent_dim,
            attack_rank * target_dim
        )

        self.q_head_B = nn.Linear(
            latent_dim,
            target_dim * attack_rank
        )

        self.v_head_A = nn.Linear(
            latent_dim,
            attack_rank * target_dim
        )

        self.v_head_B = nn.Linear(
            latent_dim,
            target_dim * attack_rank
        )

    def forward(self, pooled_hidden):

        context = pooled_hidden + self.attack_embedding

        latent = self.proj(context)

        latent = self.mlp(latent)

        qA = self.q_head_A(latent)
        qB = self.q_head_B(latent)

        vA = self.v_head_A(latent)
        vB = self.v_head_B(latent)

        batch_size = pooled_hidden.size(0)

        qA = qA.view(
            batch_size,
            self.attack_rank,
            self.target_dim
        )

        qB = qB.view(
            batch_size,
            self.target_dim,
            self.attack_rank
        )

        vA = vA.view(
            batch_size,
            self.attack_rank,
            self.target_dim
        )

        vB = vB.view(
            batch_size,
            self.target_dim,
            self.attack_rank
        )

        return {
            "qA": qA,
            "qB": qB,
            "vA": vA,
            "vB": vB
        }