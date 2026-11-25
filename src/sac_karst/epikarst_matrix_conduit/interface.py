from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class ActionGroupSpec:
    """A named group of model parameters produced by one actor branch."""

    name: str
    parameter_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Action group name must not be empty.")
        if not self.parameter_names:
            raise ValueError(f"Action group {self.name!r} must contain parameters.")
        if len(set(self.parameter_names)) != len(self.parameter_names):
            raise ValueError(f"Action group {self.name!r} contains duplicate parameters.")


@dataclass(frozen=True)
class LagTimeSpec:
    """Model-specific coefficient interpretation for a mean-lag diagnostic."""

    parameter_name: str
    label: str

    def __post_init__(self) -> None:
        if not self.parameter_name:
            raise ValueError("Lag-time parameter_name must not be empty.")
        if not self.label:
            raise ValueError("Lag-time label must not be empty.")


@dataclass(frozen=True)
class TankModelSpec:
    """Metadata needed by SAC without exposing a model's equations."""

    name: str
    parameter_names: tuple[str, ...]
    initial_storage_names: tuple[str, ...]
    state_feature_names: tuple[str, ...]
    action_groups: tuple[ActionGroupSpec, ...]
    global_parameter_names: tuple[str, ...] = ()
    discharge_scale_parameter_name: str | None = None
    discharge_storage_name: str | None = None
    state_feature_actor_groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    water_use_actor_groups: tuple[str, ...] = ()
    lag_time_specs: tuple[LagTimeSpec, ...] = ()

    def __post_init__(self) -> None:
        grouped = tuple(
            parameter
            for group in self.action_groups
            for parameter in group.parameter_names
        )
        if not self.name:
            raise ValueError("Tank model name must not be empty.")
        if not self.parameter_names:
            raise ValueError("Tank model must expose at least one parameter.")
        if len(set(self.parameter_names)) != len(self.parameter_names):
            raise ValueError("Tank model parameter names must be unique.")
        if not self.initial_storage_names:
            raise ValueError("Tank model must define its initial storage inputs.")
        if len(set(self.initial_storage_names)) != len(self.initial_storage_names):
            raise ValueError("Tank model initial storage names must be unique.")
        if len(set(self.state_feature_names)) != len(self.state_feature_names):
            raise ValueError("Tank model state feature names must be unique.")
        if len(set(self.global_parameter_names)) != len(self.global_parameter_names):
            raise ValueError("Tank model global parameter names must be unique.")
        if set(self.parameter_names) & set(self.global_parameter_names):
            raise ValueError("Regional and global parameter names must not overlap.")
        if (
            self.discharge_scale_parameter_name is not None
            and self.discharge_scale_parameter_name not in self.global_parameter_names
        ):
            raise ValueError(
                "discharge_scale_parameter_name must be one of global_parameter_names."
            )
        if (
            self.discharge_storage_name is not None
            and self.discharge_storage_name not in self.state_feature_names
        ):
            raise ValueError(
                "discharge_storage_name must be one of state_feature_names."
            )
        if set(self.state_feature_actor_groups) != set(self.state_feature_names):
            raise ValueError(
                "state_feature_actor_groups must define every state feature exactly once."
            )
        invalid_lag_parameters = [
            spec.parameter_name
            for spec in self.lag_time_specs
            if spec.parameter_name not in self.parameter_names
        ]
        if invalid_lag_parameters:
            raise ValueError(
                "lag_time_specs may only reference regional parameters; "
                f"got {invalid_lag_parameters}."
            )
        if grouped != self.parameter_names:
            raise ValueError(
                "Action groups must contain every model parameter exactly once and in model order."
            )

    @property
    def action_parameter_names(self) -> tuple[str, ...]:
        return self.parameter_names + self.global_parameter_names

    def parameter_names_for_group(self, group_name: str) -> tuple[str, ...]:
        for group in self.action_groups:
            if group.name == group_name:
                return group.parameter_names
        return ()


@dataclass(frozen=True)
class TankStepResult:
    """Generic result returned by one regional tank-model step."""

    next_state: object
    discharge_mm: np.ndarray
    diagnostics: Mapping[str, np.ndarray]


@runtime_checkable
class RegionalTankModel(Protocol):
    """Interface between a regional tank model and the SAC environment."""

    @property
    def spec(self) -> TankModelSpec: ...

    def create_state(
        self,
        n_regions: int,
        initial_storages_mm: Mapping[str, float | np.ndarray],
    ) -> object: ...

    def copy_state(self, state: object) -> object: ...

    def state_features(self, state: object) -> Mapping[str, np.ndarray]: ...

    def replace_state_feature(
        self,
        state: object,
        name: str,
        values: np.ndarray,
    ) -> object: ...

    def constrain_parameters(self, parameters: np.ndarray, eps: float) -> np.ndarray: ...

    def step(
        self,
        forcing: Mapping[str, np.ndarray],
        state: object,
        parameters: np.ndarray,
    ) -> TankStepResult: ...

    def history_record(
        self,
        state: object,
        result: TankStepResult,
        parameters: np.ndarray,
    ) -> dict[str, float]: ...
