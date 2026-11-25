from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np

from sac_karst.epikarst_matrix_conduit.constraints import constrain_coefficient_matrix
from sac_karst.epikarst_matrix_conduit.dynamics import EMCStepResult, emc_tank_step
from sac_karst.epikarst_matrix_conduit.interface import TankModelSpec, TankStepResult
from sac_karst.epikarst_matrix_conduit.structure import EMCStructureConfig


@dataclass(frozen=True)
class EMCRegionalState:
    upper: np.ndarray
    slow: np.ndarray
    fast: np.ndarray


class EMCRegionalTankModel:
    """Regional adapter exposing the current tank equations through the generic interface."""

    def __init__(self, structure: EMCStructureConfig) -> None:
        self.structure = structure

    @property
    def spec(self) -> TankModelSpec:
        return self.structure.model_spec

    def create_state(
        self,
        n_regions: int,
        initial_storages_mm: Mapping[str, float | np.ndarray],
    ) -> EMCRegionalState:
        if n_regions <= 0:
            raise ValueError("n_regions must be positive.")
        required = {"Su", "Ss", "Sf"}
        missing = required - set(initial_storages_mm)
        if missing:
            raise ValueError(f"Missing initial tank storages: {sorted(missing)}.")
        upper = self._coerce_initial_storage(initial_storages_mm["Su"], "Su", n_regions)
        slow_total = self._coerce_initial_storage(initial_storages_mm["Ss"], "Ss", n_regions)
        fast = self._coerce_initial_storage(initial_storages_mm["Sf"], "Sf", n_regions)
        return EMCRegionalState(
            upper=upper,
            slow=slow_total,
            fast=fast,
        )

    def copy_state(self, state: object) -> EMCRegionalState:
        resolved = self._coerce_state(state)
        return EMCRegionalState(
            upper=resolved.upper.copy(),
            slow=resolved.slow.copy(),
            fast=resolved.fast.copy(),
        )

    def state_features(self, state: object) -> dict[str, np.ndarray]:
        resolved = self._coerce_state(state)
        features = {"Su": resolved.upper}
        features["Ss"] = resolved.slow
        features["Sf"] = resolved.fast
        return features

    def replace_state_feature(
        self,
        state: object,
        name: str,
        values: np.ndarray,
    ) -> EMCRegionalState:
        resolved = self._coerce_state(state)
        replacement = self._coerce_regional_values(values, name, len(resolved.upper))
        if name == "Su":
            return replace(resolved, upper=replacement)
        if name == "Sf":
            return replace(resolved, fast=replacement)
        if name == "Ss":
            return replace(resolved, slow=replacement)
        raise KeyError(f"Unknown or inactive tank state feature: {name!r}.")

    def constrain_parameters(self, parameters: np.ndarray, eps: float) -> np.ndarray:
        return constrain_coefficient_matrix(
            parameters,
            self.spec.parameter_names,
            epsilon=eps,
            min_kf_minus_ks=self.structure.constraints.min_kf_minus_ks,
        )

    def step(
        self,
        forcing: Mapping[str, np.ndarray],
        state: object,
        parameters: np.ndarray,
    ) -> TankStepResult:
        resolved = self._coerce_state(state)
        if "precipitation_mm" not in forcing:
            raise ValueError("Fast-slow tank forcing requires precipitation_mm.")
        active = np.asarray(parameters, dtype=float)
        expected = (len(resolved.upper), len(self.spec.parameter_names))
        if active.shape != expected:
            raise ValueError(f"parameters must have shape {expected}, got {active.shape}.")
        tank = emc_tank_step(
            forcing["precipitation_mm"],
            resolved.upper,
            resolved.slow,
            resolved.fast,
            self.structure.expand_coefficients(active),
            upper_tank_update_order=self.structure.upper_tank_update_order,
        )
        next_state = EMCRegionalState(
            upper=np.maximum(tank.upper_next, 0.0),
            slow=np.maximum(tank.slow_next, 0.0),
            fast=np.maximum(tank.conduit_next, 0.0),
        )
        return TankStepResult(
            next_state=next_state,
            discharge_mm=np.asarray(tank.qsim_mm, dtype=float),
            diagnostics=self._diagnostics(tank),
        )

    def history_record(
        self,
        state: object,
        result: TankStepResult,
        parameters: np.ndarray,
    ) -> dict[str, float]:
        resolved = self._coerce_state(state)
        diagnostics = result.diagnostics
        record: dict[str, float] = {
            "concentrated_recharge_generated_mean_mm": float(
                np.mean(diagnostics["concentrated_recharge_generated"])
            ),
            "Su_mean_mm": float(np.mean(resolved.upper)),
            "Ss_mean_mm": float(np.mean(resolved.slow)),
            "Sf_mean_mm": float(np.mean(resolved.fast)),
        }
        for parameter_index, name in enumerate(self.spec.parameter_names):
            record[f"{name}_mean"] = float(np.mean(parameters[:, parameter_index]))
            for region_index, value in enumerate(parameters[:, parameter_index]):
                record[f"{name}_region_{region_index + 1}"] = float(value)
        for region_index, value in enumerate(resolved.upper):
            record[f"Su_region_{region_index + 1}_mm"] = float(value)
        for region_index, value in enumerate(resolved.slow):
            record[f"Ss_region_{region_index + 1}_mm"] = float(value)
        for region_index, value in enumerate(resolved.fast):
            record[f"Sf_region_{region_index + 1}_mm"] = float(value)
        for region_index, value in enumerate(diagnostics["slow_exchange"]):
            record[f"Isf_region_{region_index + 1}_mm"] = float(value)
        for region_index, value in enumerate(diagnostics["matrix_direct_discharge"]):
            record[f"qm_region_{region_index + 1}_mm"] = float(value)
        for region_index, value in enumerate(diagnostics["matrix_to_conduit_exchange"]):
            record[f"Imc_region_{region_index + 1}_mm"] = float(value)
        for prefix, key in (
            ("Ic_generated", "concentrated_recharge_generated"),
            ("qf", "conduit_discharge"),
            ("Lnet", "net_loss"),
        ):
            for region_index, value in enumerate(diagnostics[key]):
                record[f"{prefix}_region_{region_index + 1}_mm"] = float(value)
        return record

    @staticmethod
    def _diagnostics(tank: EMCStepResult) -> dict[str, np.ndarray]:
        return {
            name: np.asarray(getattr(tank, name), dtype=float)
            for name in tank.__dataclass_fields__
            if name != "qsim_mm"
        }

    def _coerce_state(self, state: object) -> EMCRegionalState:
        if not isinstance(state, EMCRegionalState):
            raise TypeError(
                "EMCRegionalTankModel requires EMCRegionalState, "
                f"got {type(state).__name__}."
            )
        n_regions = len(state.upper)
        if state.upper.shape != (n_regions,):
            raise ValueError("upper storage must be a regional vector.")
        if state.slow.shape != (n_regions,):
            raise ValueError("slow storage must be a regional vector.")
        if state.fast.shape != (n_regions,):
            raise ValueError("fast storage must be a regional vector.")
        for values in (state.upper, state.slow, state.fast):
            if not np.isfinite(values).all() or (values < 0.0).any():
                raise ValueError("Tank state values must be finite and non-negative.")
        return state

    @staticmethod
    def _coerce_regional_values(values: np.ndarray, name: str, n_regions: int) -> np.ndarray:
        resolved = np.asarray(values, dtype=float)
        if resolved.shape != (n_regions,):
            raise ValueError(f"{name} must have shape ({n_regions},), got {resolved.shape}.")
        if not np.isfinite(resolved).all() or (resolved < 0.0).any():
            raise ValueError(f"{name} must contain finite non-negative values.")
        return resolved.copy()

    @staticmethod
    def _coerce_initial_storage(
        values: float | np.ndarray,
        name: str,
        n_regions: int,
    ) -> np.ndarray:
        resolved = np.asarray(values, dtype=float)
        if resolved.ndim == 0:
            resolved = np.full(n_regions, float(resolved), dtype=float)
        if resolved.shape != (n_regions,):
            raise ValueError(
                f"Initial storage {name} must be a scalar or shape ({n_regions},), "
                f"got {resolved.shape}."
            )
        if not np.isfinite(resolved).all() or (resolved < 0.0).any():
            raise ValueError(f"Initial storage {name} must contain finite non-negative values.")
        return resolved.copy()
