from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sac_karst.sac.actors.emc import EMCGaussianActor
from sac_karst.sac.config import SACAgentConfig
from sac_karst.sac.networks import (
    CriticQ,
    init_weights,
)
from sac_karst.epikarst_matrix_conduit.structure import EMCStructureConfig


class SACAgent:
    """Minimal SAC agent for continuous actions in [-1, 1]."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: SACAgentConfig | None = None,
        structure: EMCStructureConfig | None = None,
    ) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.config = config or SACAgentConfig()
        self.structure = structure or EMCStructureConfig()
        self.device = torch.device(self.config.device)

        self.actor = self._build_actor(obs_dim, action_dim).to(self.device)
        self.critic1 = CriticQ(
            obs_dim,
            action_dim,
            self.config.critic_hidden_dims,
            norm=self.config.critic_norm,
        ).to(self.device)
        self.critic2 = CriticQ(
            obs_dim,
            action_dim,
            self.config.critic_hidden_dims,
            norm=self.config.critic_norm,
        ).to(self.device)
        self.target_critic1 = CriticQ(
            obs_dim,
            action_dim,
            self.config.critic_hidden_dims,
            norm=self.config.critic_norm,
        ).to(self.device)
        self.target_critic2 = CriticQ(
            obs_dim,
            action_dim,
            self.config.critic_hidden_dims,
            norm=self.config.critic_norm,
        ).to(self.device)
        for module in [self.actor, self.critic1, self.critic2]:
            module.apply(init_weights)
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_lr)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=self.config.critic_lr)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=self.config.critic_lr)

        self.target_entropy = self._resolve_target_entropy(action_dim)
        self.log_alpha = torch.tensor(
            np.log(self.config.initial_alpha),
            dtype=torch.float32,
            requires_grad=True,
            device=self.device,
        )
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.config.alpha_lr)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def _resolve_target_entropy(self, action_dim: int) -> float:
        if self.config.target_entropy is not None:
            return float(self.config.target_entropy)
        mode = self.config.target_entropy_mode.lower()
        if mode == "total":
            return -float(action_dim)
        if mode == "per_region":
            if self.config.n_regions is None:
                raise ValueError("n_regions is required for target_entropy_mode='per_region'.")
            global_count = len(self.structure.model_spec.global_parameter_names)
            regional_action_dim = action_dim - global_count
            if regional_action_dim % self.config.n_regions != 0:
                raise ValueError(
                    "Regional action count must be divisible by n_regions for "
                    "target_entropy_mode='per_region'."
                )
            return -float(regional_action_dim // self.config.n_regions + global_count)
        raise ValueError("target_entropy_mode must be 'per_region' or 'total'.")

    def select_action(self, observation, deterministic: bool = False) -> np.ndarray:
        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action = self.actor.deterministic(obs) if deterministic else self.actor.sample(obs)[0]
        return action.squeeze(0).cpu().numpy()

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        observations = batch["observations"].to(self.device)
        actions = batch["actions"].to(self.device)
        rewards = batch["rewards"].to(self.device)
        discounts = batch["discounts"].to(self.device)
        next_observations = batch["next_observations"].to(self.device)
        dones = batch["dones"].to(self.device)

        with torch.no_grad():
            next_actions, next_log_prob = self.actor.sample(next_observations)
            target_q = torch.min(
                self.target_critic1(next_observations, next_actions),
                self.target_critic2(next_observations, next_actions),
            )
            target_value = target_q - self.alpha.detach() * next_log_prob
            q_target = rewards + (1.0 - dones) * discounts * target_value

        q1 = self.critic1(observations, actions)
        q2 = self.critic2(observations, actions)
        critic1_loss = F.mse_loss(q1, q_target)
        critic2_loss = F.mse_loss(q2, q_target)

        self.critic1_optimizer.zero_grad(set_to_none=True)
        critic1_loss.backward()
        self.critic1_optimizer.step()

        self.critic2_optimizer.zero_grad(set_to_none=True)
        critic2_loss.backward()
        self.critic2_optimizer.step()

        self.critic1.requires_grad_(False)
        self.critic2.requires_grad_(False)
        try:
            new_actions, log_prob = self.actor.sample(observations)
            q_new = torch.min(self.critic1(observations, new_actions), self.critic2(observations, new_actions))
            actor_loss = (self.alpha.detach() * log_prob - q_new).mean()

            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
        finally:
            self.critic1.requires_grad_(True)
            self.critic2.requires_grad_(True)

        if self.config.automatic_entropy_tuning:
            alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()
        else:
            alpha_loss = torch.zeros((), device=self.device)

        self._soft_update(self.critic1, self.target_critic1)
        self._soft_update(self.critic2, self.target_critic2)

        losses = {
            "critic1_loss": float(critic1_loss.detach().cpu()),
            "critic2_loss": float(critic2_loss.detach().cpu()),
            "actor_loss": float(actor_loss.detach().cpu()),
            "alpha_loss": float(alpha_loss.detach().cpu()),
            "alpha": float(self.alpha.detach().cpu()),
        }
        _assert_finite_losses(losses)
        return losses

    def _soft_update(self, source: nn.Module, target: nn.Module) -> None:
        with torch.no_grad():
            for source_param, target_param in zip(source.parameters(), target.parameters()):
                target_param.data.mul_(1.0 - self.config.tau)
                target_param.data.add_(self.config.tau * source_param.data)

    def _build_actor(self, obs_dim: int, action_dim: int) -> nn.Module:
        if self.config.n_regions is None:
            raise ValueError("n_regions is required for the regional actor.")
        if self.config.area_weights is None:
            raise ValueError("area_weights is required for the regional actor.")
        return EMCGaussianActor(
            obs_dim=obs_dim,
            action_dim=action_dim,
            n_regions=self.config.n_regions,
            area_weights=self.config.area_weights,
            hidden_dims=self.config.actor_hidden_dims,
            log_std_bounds=self.config.policy_log_std_bounds,
            norm=self.config.actor_norm,
            hydro_season_weight=self.config.hydro_season_weight,
            kl_season_weight=self.config.kl_season_weight,
            hydro_discharge_history_weight=self.config.hydro_discharge_history_weight,
            hydro_precipitation_history_weight=self.config.hydro_precipitation_history_weight,
            discharge_history_dim=self.config.discharge_history_dim,
            precipitation_history_dim=self.config.precipitation_history_dim,
            structure=self.structure,
        )

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "target_critic1": self.target_critic1.state_dict(),
            "target_critic2": self.target_critic2.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic1_optimizer": self.critic1_optimizer.state_dict(),
            "critic2_optimizer": self.critic2_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "target_entropy": self.target_entropy,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "model_name": self.structure.model_spec.name,
            "parameter_names": self.structure.model_spec.action_parameter_names,
        }

    def load_state_dict(self, state: dict) -> None:
        if int(state["obs_dim"]) != self.obs_dim:
            raise ValueError("Agent observation dimension does not match checkpoint.")
        if int(state["action_dim"]) != self.action_dim:
            raise ValueError("Agent action dimension does not match checkpoint.")
        checkpoint_names = tuple(
            state.get("parameter_names", state.get("coefficient_names", ()))
        )
        if checkpoint_names and checkpoint_names != self.structure.model_spec.action_parameter_names:
            raise ValueError("Agent parameter schema does not match checkpoint.")
        checkpoint_model = state.get("model_name")
        if checkpoint_model and checkpoint_model != self.structure.model_spec.name:
            raise ValueError("Agent tank-model type does not match checkpoint.")
        self.actor.load_state_dict(state["actor"])
        self.critic1.load_state_dict(state["critic1"])
        self.critic2.load_state_dict(state["critic2"])
        self.target_critic1.load_state_dict(state["target_critic1"])
        self.target_critic2.load_state_dict(state["target_critic2"])
        self.log_alpha.data.copy_(state["log_alpha"].to(self.device))
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic1_optimizer.load_state_dict(state["critic1_optimizer"])
        self.critic2_optimizer.load_state_dict(state["critic2_optimizer"])
        self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])


def _assert_finite_losses(losses: dict[str, float]) -> None:
    for name, value in losses.items():
        if not np.isfinite(value):
            raise FloatingPointError(f"{name} is not finite: {value}")
