from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.distributions import Normal

from sac_karst.sac.networks import build_mlp, build_mlp_body


def validate_feature_indices(
    indices: Sequence[int],
    *,
    name: str,
    features_per_region: int,
) -> tuple[int, ...]:
    resolved = tuple(int(index) for index in indices)
    if not resolved:
        raise ValueError(f"{name} must contain at least one feature index.")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{name} must contain distinct feature indices.")
    if min(resolved) < 0 or max(resolved) >= features_per_region:
        raise ValueError(
            f"{name} must contain valid per-region feature indices; "
            f"got {resolved} for {features_per_region} features."
        )
    return resolved


class RegionalHydroGaussianActorBase(nn.Module):
    """Shared regional hydrology, season, and history encoders."""

    def __init__(
        self,
        *,
        obs_dim: int,
        action_dim: int,
        n_regions: int,
        area_weights: Sequence[float],
        features_per_region: int,
        global_feature_dim: int,
        hydro_feature_indices: Sequence[int],
        month_feature_indices: Sequence[int],
        hydro_action_dim_per_region: int,
        hidden_dims: Sequence[int],
        log_std_bounds: tuple[float, float],
        norm: str,
        hydro_season_weight: float,
        hydro_discharge_history_weight: float,
        hydro_precipitation_history_weight: float,
        discharge_history_dim: int,
        precipitation_history_dim: int,
        defer_hydrology_modules: bool = False,
    ) -> None:
        super().__init__()
        if n_regions <= 0:
            raise ValueError(f"n_regions must be positive, got {n_regions}.")
        if discharge_history_dim < 0 or precipitation_history_dim < 0:
            raise ValueError("History dimensions must be non-negative.")
        if global_feature_dim < 0:
            raise ValueError("global_feature_dim must be non-negative.")
        expected_obs_dim = (
            n_regions * features_per_region
            + discharge_history_dim
            + precipitation_history_dim
            + global_feature_dim
        )
        if obs_dim != expected_obs_dim:
            raise ValueError(
                f"obs_dim must be {expected_obs_dim} for this actor layout, got {obs_dim}."
            )
        lower_log_std, upper_log_std = (float(value) for value in log_std_bounds)
        if lower_log_std >= upper_log_std:
            raise ValueError("log_std_bounds must satisfy lower < upper.")

        weights = torch.as_tensor(area_weights, dtype=torch.float32)
        if weights.ndim != 1 or len(weights) != n_regions:
            raise ValueError("area_weights must contain one value per region.")
        if torch.any(weights < 0) or torch.sum(weights) <= 0:
            raise ValueError("area_weights must be non-negative and sum to a positive value.")

        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.n_regions = int(n_regions)
        self.features_per_region = int(features_per_region)
        self.regional_observation_dim = self.n_regions * self.features_per_region
        self.discharge_history_dim = int(discharge_history_dim)
        self.precipitation_history_dim = int(precipitation_history_dim)
        self.global_feature_dim = int(global_feature_dim)
        self.hydro_action_dim_per_region = int(hydro_action_dim_per_region)
        self.log_std_bounds = (lower_log_std, upper_log_std)
        self.month_feature_indices = validate_feature_indices(
            month_feature_indices,
            name="month_feature_indices",
            features_per_region=self.features_per_region,
        )
        if len(self.month_feature_indices) != 2:
            raise ValueError("month_feature_indices must contain month_sin and month_cos.")
        self.hydro_feature_indices = validate_feature_indices(
            hydro_feature_indices,
            name="hydro_feature_indices",
            features_per_region=self.features_per_region,
        )
        self.hydro_features_per_region = len(self.hydro_feature_indices)
        self.hidden_dims = tuple(int(value) for value in hidden_dims)
        self.norm = str(norm)
        self.hydro_season_weight = self._non_negative_weight(
            hydro_season_weight,
            "hydro_season_weight",
        )
        self.hydro_discharge_history_weight = self._non_negative_weight(
            hydro_discharge_history_weight,
            "hydro_discharge_history_weight",
        )
        self.hydro_precipitation_history_weight = self._non_negative_weight(
            hydro_precipitation_history_weight,
            "hydro_precipitation_history_weight",
        )
        self.register_buffer("area_weights", (weights / torch.sum(weights)).view(1, n_regions, 1))

        if not defer_hydrology_modules:
            self._initialize_hydrology_modules()

    def _initialize_hydrology_modules(self) -> None:
        hydro_dim = self._build_hydro_encoder()
        self._build_season_modules(hydro_dim)
        self._build_history_encoders(hydro_dim)
        self._build_hydro_decoder(hydro_dim)

    def _build_hydro_encoder(self) -> int:
        self.hydro_encoder, hydro_dim = build_mlp_body(
            input_dim=2 * self.hydro_features_per_region,
            hidden_dims=self.hidden_dims,
            norm=self.norm,
        )
        self.hydro_latent_dim = hydro_dim
        return hydro_dim

    def _build_season_modules(self, hydro_dim: int) -> None:
        self.season_encoder, season_dim = build_mlp_body(
            input_dim=2,
            hidden_dims=self.hidden_dims,
            norm=self.norm,
        )
        self.season_latent_dim = season_dim
        self.season_projection = (
            nn.Identity() if season_dim == hydro_dim else nn.Linear(season_dim, hydro_dim)
        )

    def _build_history_encoders(self, hydro_dim: int) -> None:
        self.discharge_history_encoder, self.discharge_history_projection = self._history_encoder(
            self.discharge_history_dim,
            hydro_dim,
            self.hidden_dims,
            self.norm,
        )
        self.precipitation_history_encoder, self.precipitation_history_projection = self._history_encoder(
            self.precipitation_history_dim,
            hydro_dim,
            self.hidden_dims,
            self.norm,
        )

    def _build_hydro_decoder(self, hydro_dim: int) -> None:
        self.hydro_decoder = build_mlp(
            input_dim=hydro_dim,
            hidden_dims=self.hidden_dims,
            output_dim=2 * self.hydro_action_dim_per_region,
            norm=self.norm,
        )

    @staticmethod
    def _non_negative_weight(value: float, name: str) -> float:
        resolved = float(value)
        if not math.isfinite(resolved) or resolved < 0.0:
            raise ValueError(f"{name} must be a finite non-negative value.")
        return resolved

    @staticmethod
    def _history_encoder(
        input_dim: int,
        output_dim: int,
        hidden_dims: Sequence[int],
        norm: str,
    ) -> tuple[nn.Module | None, nn.Module | None]:
        if input_dim == 0:
            return None, None
        encoder, encoded_dim = build_mlp_body(input_dim, hidden_dims, norm=norm)
        projection = nn.Identity() if encoded_dim == output_dim else nn.Linear(encoded_dim, output_dim)
        return encoder, projection

    def split_observations(
        self,
        observations: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if observations.ndim != 2 or observations.shape[1] != self.obs_dim:
            raise ValueError(
                f"observations must have shape (batch, {self.obs_dim}), got {tuple(observations.shape)}."
            )
        batch_size = observations.shape[0]
        regional = observations[:, : self.regional_observation_dim].view(
            batch_size,
            self.n_regions,
            self.features_per_region,
        )
        discharge_start = self.regional_observation_dim
        discharge_end = discharge_start + self.discharge_history_dim
        precipitation_end = discharge_end + self.precipitation_history_dim
        return (
            regional,
            observations[:, discharge_start:discharge_end],
            observations[:, discharge_end:precipitation_end],
            observations[:, precipitation_end:],
        )

    def hydrology_distribution(
        self,
        regional: torch.Tensor,
        discharge_history: torch.Tensor,
        precipitation_history: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        season_features = regional[:, 0, list(self.month_feature_indices)]
        hydro_features = regional[:, :, list(self.hydro_feature_indices)]
        hydro_context = torch.sum(hydro_features * self.area_weights, dim=1, keepdim=True)
        hydro_input = torch.cat(
            [hydro_features, hydro_context.expand(-1, self.n_regions, -1)],
            dim=-1,
        )
        hydro_latent = self.hydro_encoder(hydro_input)
        season_base = self.season_encoder(season_features)
        season_latent = self.season_projection(season_base).unsqueeze(1)
        hydro_latent = hydro_latent + self.hydro_season_weight * season_latent
        hydro_latent = self._add_history(
            hydro_latent,
            discharge_history,
            self.discharge_history_encoder,
            self.discharge_history_projection,
            self.hydro_discharge_history_weight,
        )
        hydro_latent = self._add_history(
            hydro_latent,
            precipitation_history,
            self.precipitation_history_encoder,
            self.precipitation_history_projection,
            self.hydro_precipitation_history_weight,
        )
        mean, log_std = self.hydro_decoder(hydro_latent).chunk(2, dim=-1)
        return mean, log_std, season_base

    @staticmethod
    def _add_history(
        latent: torch.Tensor,
        history: torch.Tensor,
        encoder: nn.Module | None,
        projection: nn.Module | None,
        weight: float,
    ) -> torch.Tensor:
        if encoder is None or projection is None:
            return latent
        encoded = projection(encoder(history)).unsqueeze(1)
        return latent + weight * encoded

    def clamp_log_std(self, log_std: torch.Tensor) -> torch.Tensor:
        return torch.clamp(log_std, self.log_std_bounds[0], self.log_std_bounds[1])

    def sample(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self(observations)
        normal = Normal(mean, log_std.exp())
        raw_action = normal.rsample()
        action = torch.tanh(raw_action)
        log_prob = normal.log_prob(raw_action) - torch.log(1 - action.pow(2) + 1e-6)
        return action, log_prob.sum(dim=-1, keepdim=True)

    def deterministic(self, observations: torch.Tensor) -> torch.Tensor:
        mean, _ = self(observations)
        return torch.tanh(mean)
