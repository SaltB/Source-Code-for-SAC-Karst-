from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
import math

import numpy as np

from sac_karst.epikarst_matrix_conduit.interface import ActionGroupSpec, LagTimeSpec, TankModelSpec


CANONICAL_COEFFICIENT_NAMES = ("kp", "ku", "kr", "kd", "ks", "kf", "kmq", "kl")
UPPER_TANK_UPDATE_ORDERS = ("release_then_recharge", "recharge_then_release")


@dataclass(frozen=True)
class EMCConstraintConfig:
    """Optional coefficient relations in addition to per-tank mass balance."""

    min_kf_minus_ks: float | None = 1e-4

    def __post_init__(self) -> None:
        if self.min_kf_minus_ks is None:
            return
        minimum_gap = float(self.min_kf_minus_ks)
        if not math.isfinite(minimum_gap) or not 0.0 < minimum_gap < 1.0:
            raise ValueError(
                "model.constraints.min_kf_minus_ks must be null or a finite value in (0, 1)."
            )
        object.__setattr__(self, "min_kf_minus_ks", minimum_gap)


@dataclass(frozen=True)
class EMCStructureConfig:
    """Structural choices shared by static calibration, simulation, and SAC."""

    use_delayed_concentrated_recharge: bool = True
    use_direct_matrix_discharge: bool = False
    use_net_loss: bool = True
    upper_tank_update_order: str = "release_then_recharge"
    constraints: EMCConstraintConfig = field(default_factory=EMCConstraintConfig)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "use_delayed_concentrated_recharge",
            bool(self.use_delayed_concentrated_recharge),
        )
        object.__setattr__(
            self,
            "use_net_loss",
            bool(self.use_net_loss),
        )
        object.__setattr__(
            self,
            "use_direct_matrix_discharge",
            bool(self.use_direct_matrix_discharge),
        )
        update_order = str(self.upper_tank_update_order)
        if update_order not in UPPER_TANK_UPDATE_ORDERS:
            raise ValueError(
                "model.upper_tank_update_order must be one of "
                f"{UPPER_TANK_UPDATE_ORDERS}; got {update_order!r}."
            )
        object.__setattr__(self, "upper_tank_update_order", update_order)
        if not isinstance(self.constraints, EMCConstraintConfig):
            raise TypeError("model.constraints must be a EMCConstraintConfig instance.")

    @cached_property
    def coefficient_names(self) -> tuple[str, ...]:
        disabled = set()
        if not self.use_delayed_concentrated_recharge:
            disabled.add("kd")
        if not self.use_direct_matrix_discharge:
            disabled.add("kmq")
        if not self.use_net_loss:
            disabled.add("kl")
        return tuple(name for name in CANONICAL_COEFFICIENT_NAMES if name not in disabled)

    @cached_property
    def hydrological_coefficient_names(self) -> tuple[str, ...]:
        return tuple(name for name in self.coefficient_names if name != "kl")

    @cached_property
    def action_parameter_names(self) -> tuple[str, ...]:
        return self.model_spec.action_parameter_names

    @cached_property
    def state_feature_names(self) -> tuple[str, ...]:
        return ("Su", "Ss", "Sf")

    @cached_property
    def action_groups(self) -> tuple[ActionGroupSpec, ...]:
        groups = [ActionGroupSpec("hydrology", self.hydrological_coefficient_names)]
        if self.use_net_loss:
            groups.append(ActionGroupSpec("net_loss", ("kl",)))
        return tuple(groups)

    @cached_property
    def model_spec(self) -> TankModelSpec:
        initial_storage_names = ["Su", "Ss", "Sf"]
        state_feature_actor_groups = {
            "Su": ("hydrology",),
            "Ss": ("hydrology", "net_loss"),
            "Sf": ("hydrology",),
        }
        return TankModelSpec(
            name="epikarst_matrix_conduit_karst",
            parameter_names=self.coefficient_names,
            initial_storage_names=tuple(initial_storage_names),
            state_feature_names=self.state_feature_names,
            action_groups=self.action_groups,
            discharge_storage_name="Sf",
            state_feature_actor_groups=state_feature_actor_groups,
            water_use_actor_groups=("net_loss",) if self.use_net_loss else (),
            lag_time_specs=(
                LagTimeSpec("ku", "Upper-tank release mean lag"),
                LagTimeSpec("ks", "Matrix exchange mean lag"),
                LagTimeSpec("kf", "Conduit drainage mean lag"),
            ),
        )

    def expand_coefficients(self, coefficients: np.ndarray) -> np.ndarray:
        """Expand active coefficients to the canonical eight-column dynamics schema."""
        values = np.asarray(coefficients, dtype=float)
        if values.shape[-1] != len(self.coefficient_names):
            raise ValueError(
                f"Expected {len(self.coefficient_names)} active coefficients, got {values.shape[-1]}."
            )
        expanded = np.zeros(values.shape[:-1] + (len(CANONICAL_COEFFICIENT_NAMES),), dtype=float)
        for active_index, name in enumerate(self.coefficient_names):
            expanded[..., CANONICAL_COEFFICIENT_NAMES.index(name)] = values[..., active_index]
        return expanded
