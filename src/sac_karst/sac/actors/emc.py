from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from sac_karst.sac.actors.common import (
    RegionalHydroGaussianActorBase,
    validate_feature_indices,
)
from sac_karst.sac.features import build_feature_layout
from sac_karst.sac.networks import build_mlp, build_mlp_body
from sac_karst.epikarst_matrix_conduit.structure import EMCStructureConfig


class EMCGaussianActor(RegionalHydroGaussianActorBase):
    """Actor for the epikarst-matrix-conduit model with an optional kl branch."""

    def __init__(
        self,
        *,
        obs_dim: int,
        action_dim: int,
        n_regions: int,
        area_weights: Sequence[float],
        hidden_dims: Sequence[int] = (256, 256),
        log_std_bounds: tuple[float, float] = (-5.0, -0.5),
        norm: str = "none",
        hydro_season_weight: float = 1.0,
        kl_season_weight: float = 0.0,
        hydro_discharge_history_weight: float = 1.0,
        hydro_precipitation_history_weight: float = 1.0,
        discharge_history_dim: int = 0,
        precipitation_history_dim: int = 0,
        structure: EMCStructureConfig | None = None,
    ) -> None:
        resolved = structure or EMCStructureConfig()
        layout = build_feature_layout(resolved)
        expected_action_dim = n_regions * len(resolved.coefficient_names)
        if action_dim != expected_action_dim:
            raise ValueError(
                f"action_dim must be {expected_action_dim} for epikarst_matrix_conduit_karst, got {action_dim}."
            )
        super().__init__(
            obs_dim=obs_dim,
            action_dim=action_dim,
            n_regions=n_regions,
            area_weights=area_weights,
            features_per_region=len(layout.names_per_subregion),
            global_feature_dim=0,
            hydro_feature_indices=layout.indices_for_actor_group("hydrology"),
            month_feature_indices=layout.indices_for_actor_group("season"),
            hydro_action_dim_per_region=len(resolved.hydrological_coefficient_names),
            hidden_dims=hidden_dims,
            log_std_bounds=log_std_bounds,
            norm=norm,
            hydro_season_weight=hydro_season_weight,
            hydro_discharge_history_weight=hydro_discharge_history_weight,
            hydro_precipitation_history_weight=hydro_precipitation_history_weight,
            discharge_history_dim=discharge_history_dim,
            precipitation_history_dim=precipitation_history_dim,
            defer_hydrology_modules=True,
        )
        self.action_dim_per_region = len(resolved.coefficient_names)
        self.regional_action_dim = action_dim
        self.global_action_dim = 0
        self.kl_season_weight = self._non_negative_weight(kl_season_weight, "kl_season_weight")
        self.kl_feature_indices = (
            validate_feature_indices(
                layout.indices_for_actor_group("net_loss"),
                name="kl_feature_indices",
                features_per_region=self.features_per_region,
            )
            if resolved.use_net_loss
            else ()
        )
        self.kl_features_per_region = len(self.kl_feature_indices)
        hydro_dim = self._build_hydro_encoder()
        if resolved.use_net_loss:
            self.kl_encoder, kl_dim = build_mlp_body(
                input_dim=2 * self.kl_features_per_region,
                hidden_dims=hidden_dims,
                norm=norm,
            )
        else:
            self.kl_encoder = None
            kl_dim = None

        self._build_season_modules(hydro_dim)
        if kl_dim is None:
            self.kl_season_projection = None
        else:
            self.kl_season_projection = (
                nn.Identity()
                if self.season_latent_dim == kl_dim
                else nn.Linear(self.season_latent_dim, kl_dim)
            )
        self._build_history_encoders(hydro_dim)
        self._build_hydro_decoder(hydro_dim)
        self.kl_decoder = (
            None
            if kl_dim is None
            else build_mlp(
                input_dim=kl_dim,
                hidden_dims=hidden_dims,
                output_dim=2,
                norm=norm,
            )
        )

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        regional, discharge_history, precipitation_history, _ = self.split_observations(observations)
        hydro_mean, hydro_log_std, season_base = self.hydrology_distribution(
            regional,
            discharge_history,
            precipitation_history,
        )
        if self.kl_encoder is None or self.kl_decoder is None or self.kl_season_projection is None:
            mean = hydro_mean.reshape(observations.shape[0], self.regional_action_dim)
            log_std = hydro_log_std.reshape(observations.shape[0], self.regional_action_dim)
        else:
            kl_features = regional[:, :, list(self.kl_feature_indices)]
            kl_context = torch.sum(kl_features * self.area_weights, dim=1, keepdim=True)
            kl_input = torch.cat(
                [kl_features, kl_context.expand(-1, self.n_regions, -1)],
                dim=-1,
            )
            kl_latent = self.kl_encoder(kl_input)
            kl_latent = kl_latent + self.kl_season_weight * self.kl_season_projection(
                season_base
            ).unsqueeze(1)
            kl_mean, kl_log_std = self.kl_decoder(kl_latent).chunk(2, dim=-1)
            mean = torch.cat([hydro_mean, kl_mean], dim=-1).reshape(
                observations.shape[0],
                self.regional_action_dim,
            )
            log_std = torch.cat([hydro_log_std, kl_log_std], dim=-1).reshape(
                observations.shape[0],
                self.regional_action_dim,
            )
        return mean, self.clamp_log_std(log_std)
