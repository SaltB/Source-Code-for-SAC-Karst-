from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn


def build_mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    *,
    norm: str = "none",
) -> nn.Sequential:
    body, last_dim = build_mlp_body(input_dim, hidden_dims, norm=norm)
    layers = list(body.children())
    layers.append(nn.Linear(last_dim, output_dim))
    return nn.Sequential(*layers)


def build_mlp_body(
    input_dim: int,
    hidden_dims: Sequence[int],
    *,
    norm: str = "none",
) -> tuple[nn.Sequential, int]:
    resolved_norm = _normalize_norm_name(norm)
    layers: list[nn.Module] = []
    last_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(last_dim, hidden_dim))
        if resolved_norm == "layernorm":
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.ReLU())
        last_dim = hidden_dim
    return nn.Sequential(*layers), last_dim


def _normalize_norm_name(norm: str) -> str:
    resolved = str(norm).strip().lower()
    if resolved not in {"none", "layernorm"}:
        raise ValueError("norm must be 'none' or 'layernorm'.")
    return resolved


class CriticQ(nn.Module):
    """State-action value network shared by every tank-model actor."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int] = (256, 256),
        norm: str = "none",
    ) -> None:
        super().__init__()
        self.net = build_mlp(obs_dim + action_dim, hidden_dims, 1, norm=norm)

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([observations, actions], dim=-1))


def init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        bound = 1 / math.sqrt(module.in_features)
        nn.init.uniform_(module.weight, -bound, bound)
        nn.init.uniform_(module.bias, -bound, bound)
