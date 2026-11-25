from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from sac_karst.sac.config import (
    SACDischargeTargetConfig,
    SACEnvironmentConfig,
    SACParameterizationConfig,
)
from sac_karst.sac.features import SACFeatureDataset, load_feature_dataset_from_project
from sac_karst.sac.normalization import FeatureNormalizer
from sac_karst.sac.parameterization import (
    SACParameterization,
    build_sac_parameterization_from_project,
)
from sac_karst.sac.transforms import LatentCoefficientController
from sac_karst.epikarst_matrix_conduit.interface import RegionalTankModel
from sac_karst.epikarst_matrix_conduit.structure import EMCStructureConfig
from sac_karst.epikarst_matrix_conduit.units import mm_month_to_m3s
from sac_karst.epikarst_matrix_conduit.regional import EMCRegionalTankModel


def _date_slice_indices(dates: pd.DatetimeIndex, config: SACEnvironmentConfig) -> np.ndarray:
    mask = np.ones(len(dates), dtype=bool)
    if config.start_date is not None:
        mask &= dates >= pd.Timestamp(config.start_date)
    if config.end_date is not None:
        mask &= dates <= pd.Timestamp(config.end_date)
    return np.flatnonzero(mask)


@dataclass(frozen=True)
class SACStepResult:
    observation: np.ndarray
    reward: float
    done: bool
    info: dict[str, float]


@dataclass(frozen=True)
class SACEnvironmentState:
    tank_state: object
    coefficient_history: np.ndarray
    global_coefficient_history: np.ndarray | None = None


class SACEnvironment:
    """Sequential environment used by SAC to control regional tank coefficients."""

    def __init__(
        self,
        dataset: SACFeatureDataset,
        parameterization: SACParameterization,
        config: SACEnvironmentConfig | None = None,
        structure: EMCStructureConfig | None = None,
        tank_model: RegionalTankModel | None = None,
        normalizer: FeatureNormalizer | None = None,
        reward_error_scale_reference_std: float | None = None,
    ) -> None:
        self.dataset = dataset
        self.parameterization = parameterization
        self.config = config or SACEnvironmentConfig()
        self.structure = structure or EMCStructureConfig()
        if dataset.structure != self.structure:
            raise ValueError(
                f"Dataset and environment model structures differ: {dataset.structure} != {self.structure}."
            )
        if parameterization.structure != self.structure:
            raise ValueError(
                "Parameterization and environment model structures differ: "
                f"{parameterization.structure} != {self.structure}."
            )
        self.tank_model = tank_model or EMCRegionalTankModel(self.structure)
        if self.tank_model.spec.parameter_names != self.structure.coefficient_names:
            raise ValueError(
                "Tank model parameters and configured structure coefficients differ: "
                f"{self.tank_model.spec.parameter_names} != {self.structure.coefficient_names}."
            )
        self.normalizer = normalizer
        self.precipitation_reference_scale = np.maximum(
            np.median(dataset.precipitation_matrix, axis=0),
            self.config.eps,
        )
        self.precipitation_same_month_anomaly = self._build_same_month_precipitation_anomaly()
        self.controller = LatentCoefficientController(
            parameterization=parameterization,
            n_subregions=dataset.n_subregions,
            eps=self.config.eps,
            same_month_reference_mode=self.config.same_month_reference_mode,
            same_month_reference_window_years=self.config.same_month_reference_window_years,
            same_month_update_rate={
                name: self.config.same_month_update_rate[name]
                for name in self.tank_model.spec.parameter_names
            },
            same_month_max_update_rate=(
                None
                if self.config.same_month_max_update_rate is None
                else {
                    name: self.config.same_month_max_update_rate[name]
                    for name in self.tank_model.spec.parameter_names
                }
            ),
            parameter_constraint=self.tank_model.constrain_parameters,
        )
        global_names = self.tank_model.spec.global_parameter_names
        self.global_controller = (
            LatentCoefficientController(
                parameterization=parameterization,
                n_subregions=1,
                parameter_names=global_names,
                smooth_without_history=True,
                eps=self.config.eps,
                same_month_reference_mode=self.config.same_month_reference_mode,
                same_month_reference_window_years=self.config.same_month_reference_window_years,
                same_month_update_rate={
                    name: self.config.same_month_update_rate[name]
                    for name in global_names
                },
                same_month_max_update_rate=None,
            )
            if global_names
            else None
        )
        self.active_indices = self._active_indices()
        active_q = dataset.q_target_m3s.iloc[self.active_indices]
        q_std = (
            float(active_q.std(ddof=0))
            if reward_error_scale_reference_std is None
            else float(reward_error_scale_reference_std)
        )
        self.q_std = q_std if np.isfinite(q_std) and q_std > self.config.eps else float(self.config.eps)
        self._validate_error_scale_config()
        self.q_error_scale = self._error_scale(active_q)
        self.reset()

    @property
    def action_dim(self) -> int:
        return (
            self.regional_action_dim
            + len(self.tank_model.spec.global_parameter_names)
        )

    @property
    def regional_action_dim(self) -> int:
        return self.dataset.n_subregions * len(self.tank_model.spec.parameter_names)

    @property
    def observation_dim(self) -> int:
        return len(self._observation)

    @classmethod
    def from_project(
        cls,
        data_dir: str | Path = "data",
        config: SACEnvironmentConfig | None = None,
        structure: EMCStructureConfig | None = None,
        tank_model: RegionalTankModel | None = None,
        discharge_target: SACDischargeTargetConfig | None = None,
        spatial_groups: dict[str, tuple[str, ...]] | None = None,
        parameterization_config: SACParameterizationConfig | None = None,
        parameterization: SACParameterization | None = None,
        normalize_observation: bool = False,
        normalizer: FeatureNormalizer | None = None,
        reward_error_scale_reference_std: float | None = None,
    ) -> "SACEnvironment":
        resolved_config = config or SACEnvironmentConfig()
        resolved_structure = structure or EMCStructureConfig()
        dataset = load_feature_dataset_from_project(
            data_dir,
            structure=resolved_structure,
            discharge_target=discharge_target,
            discharge_history_source=resolved_config.discharge_history_source,
            water_use_ele_source=resolved_config.water_use_ele_source,
            water_use_ele_trend_window_months=resolved_config.water_use_ele_trend_window_months,
            spatial_groups=spatial_groups,
        )
        default_parameterization_config = SACParameterizationConfig()
        default_parameterization_config = replace(
            default_parameterization_config,
            static_calibration=replace(
                default_parameterization_config.static_calibration,
                enabled=False,
            ),
        )
        resolved_parameterization = parameterization or build_sac_parameterization_from_project(
            data_dir,
            parameterization_config or default_parameterization_config,
            resolved_structure,
            discharge_target,
            spatial_groups,
        )
        resolved_tank_model = tank_model or EMCRegionalTankModel(resolved_structure)
        resolved_normalizer = normalizer
        if resolved_normalizer is None and normalize_observation:
            resolved_normalizer = FeatureNormalizer.fit_from_dataset(
                dataset,
                resolved_parameterization,
                resolved_tank_model,
                indices=_date_slice_indices(dataset.dates, resolved_config),
                discharge_history_lags=resolved_config.discharge_history_lags,
                precipitation_history_lags=resolved_config.precipitation_history_lags,
                mode=resolved_config.observation_normalization_mode,
                storage_scale_fraction=resolved_config.observation_storage_scale_fraction,
                eps=resolved_config.eps,
            )
        return cls(
            dataset=dataset,
            parameterization=resolved_parameterization,
            config=resolved_config,
            structure=resolved_structure,
            tank_model=resolved_tank_model,
            normalizer=resolved_normalizer,
            reward_error_scale_reference_std=reward_error_scale_reference_std,
        )

    def reset(
        self,
        *,
        initial_tank_state: object | None = None,
        initial_coefficient_history=None,
        initial_global_coefficient_history=None,
        record_detail: bool = True,
    ) -> np.ndarray:
        self.position = 0
        self.step_index = int(self.active_indices[self.position])
        if initial_tank_state is not None:
            self.tank_state = self.tank_model.copy_state(initial_tank_state)
        else:
            self.tank_state = self.tank_model.create_state(
                self.dataset.n_subregions,
                self.parameterization.initial_storages_mm,
            )
        self.controller.reset(initial_coefficient_history)
        if self.global_controller is not None:
            self.global_controller.reset(initial_global_coefficient_history)
        self.record_detail = bool(record_detail)
        self.records: list[dict[str, float | pd.Timestamp]] = []
        self._observation = self._make_observation()
        return self._observation.copy()

    def step(self, action) -> SACStepResult:
        if self.position >= len(self.active_indices):
            raise RuntimeError("Environment is already done; call reset().")

        date = self.dataset.dates[self.step_index]
        flat_action = np.asarray(action, dtype=float).reshape(-1)
        if len(flat_action) != self.action_dim:
            raise ValueError(f"action must contain {self.action_dim} values, got {len(flat_action)}.")
        action_matrix = flat_action[: self.regional_action_dim].reshape(
            self.dataset.n_subregions,
            len(self.tank_model.spec.parameter_names),
        )
        precipitation_anomaly = self._same_month_precipitation_anomaly()
        coefficients = self.controller.apply_action(
            action_matrix,
            precipitation_anomaly=precipitation_anomaly,
        )
        effective_update_rate = self.controller.effective_update_rate()
        if self.global_controller is None:
            global_coefficients = np.empty(0, dtype=float)
            global_update_rate = np.empty(0, dtype=float)
            outlet_scale = 1.0
        else:
            global_coefficients = self.global_controller.apply_action(
                flat_action[self.regional_action_dim :].reshape(1, -1)
            )[0]
            global_update_rate = self.global_controller.effective_update_rate()[0]
            global_values = dict(
                zip(self.tank_model.spec.global_parameter_names, global_coefficients)
            )
            scale_name = self.tank_model.spec.discharge_scale_parameter_name
            outlet_scale = float(global_values.get(scale_name, 1.0))
        state_before = self.tank_state
        tank = self.tank_model.step(
            self.dataset.forcing_at(self.step_index),
            state_before,
            coefficients,
        )
        days = float(self.dataset.dates[self.step_index].days_in_month)
        region_qsim_m3s = mm_month_to_m3s(tank.discharge_mm, self.dataset.areas_km2, days)
        regional_sum_m3s = float(np.sum(region_qsim_m3s))
        qsim_m3s = outlet_scale * regional_sum_m3s
        qsim_mm = outlet_scale * float(
            np.average(tank.discharge_mm, weights=self.dataset.areas_km2)
        )

        qtarget = self.dataset.q_target_at(self.step_index)
        qactual = self.dataset.q_actual_at(self.step_index)
        qtarget_lags = self.dataset.discharge_history_values(
            self.step_index,
            self.config.discharge_history_lags,
        )
        q_error_scale = float(self.q_error_scale[self.position])
        discharge_error = ((qsim_m3s - qtarget) / q_error_scale) ** 2
        reward = -discharge_error
        human_depletion_m3s = qtarget - qactual
        qsim_restored_actual_m3s = qsim_m3s - human_depletion_m3s

        record: dict[str, float | pd.Timestamp] = {
            "date": date,
            "Qsim_m3s": qsim_m3s,
            "Qregional_sum_m3s": regional_sum_m3s,
            "outlet_scale": outlet_scale,
            "Qobs_m3s": qtarget,
            "Qtarget_m3s": qtarget,
            "Qactual_m3s": qactual,
            "human_depletion_m3s": human_depletion_m3s,
            "Qsim_natural_m3s": qsim_m3s,
            "Qsim_restored_actual_m3s": qsim_restored_actual_m3s,
            "reward": reward,
            "discharge_error": discharge_error,
            "q_error_scale_m3s": q_error_scale,
        }
        if self.record_detail:
            record.update(
                {
                    **{
                        f"Qtarget_lag{lag}_m3s": float(value)
                        for lag, value in zip(self.config.discharge_history_lags, qtarget_lags)
                    },
                    **{
                        f"{name}_mean": float(value)
                        for name, value in zip(
                            self.tank_model.spec.global_parameter_names,
                            global_coefficients,
                        )
                    },
                    **{
                        f"{name}_update_rate": float(value)
                        for name, value in zip(
                            self.tank_model.spec.global_parameter_names,
                            global_update_rate,
                        )
                    },
                    "qsim_mm_area_weighted": qsim_mm,
                    "precipitation_same_month_anomaly_mean": float(np.mean(precipitation_anomaly)),
                    **{
                        f"precipitation_same_month_anomaly_region_{i + 1}": float(value)
                        for i, value in enumerate(precipitation_anomaly)
                    },
                    **{
                        f"{name}_update_rate_mean": float(np.mean(effective_update_rate[:, j]))
                        for j, name in enumerate(self.tank_model.spec.parameter_names)
                    },
                    **{
                        f"{name}_update_rate_region_{i + 1}": float(effective_update_rate[i, j])
                        for j, name in enumerate(self.tank_model.spec.parameter_names)
                        for i in range(self.dataset.n_subregions)
                    },
                    **self.tank_model.history_record(state_before, tank, coefficients),
                }
            )
        self.records.append(record)

        self.tank_state = tank.next_state
        self.position += 1
        done = self.position >= len(self.active_indices)
        if not done:
            self.step_index = int(self.active_indices[self.position])
        self._observation = self._make_observation() if not done else np.zeros_like(self._observation)

        return SACStepResult(
            observation=self._observation.copy(),
            reward=float(reward),
            done=done,
            info={
                "Qsim_m3s": float(qsim_m3s),
                "Qregional_sum_m3s": float(regional_sum_m3s),
                "outlet_scale": float(outlet_scale),
                "Qobs_m3s": float(qtarget),
                "Qtarget_m3s": float(qtarget),
                "Qactual_m3s": float(qactual),
                "human_depletion_m3s": float(human_depletion_m3s),
                "Qsim_restored_actual_m3s": float(qsim_restored_actual_m3s),
                "discharge_error": float(discharge_error),
                "q_error_scale_m3s": float(q_error_scale),
                "precipitation_same_month_anomaly_mean": float(np.mean(precipitation_anomaly)),
            },
        )

    def history_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def state_snapshot(self) -> SACEnvironmentState:
        return SACEnvironmentState(
            tank_state=self.tank_model.copy_state(self.tank_state),
            coefficient_history=self.controller.coefficient_history(),
            global_coefficient_history=(
                None
                if self.global_controller is None
                else self.global_controller.coefficient_history()
            ),
        )

    def replace_latent_state(
        self,
        state: SACEnvironmentState,
        observation: np.ndarray | None = None,
    ) -> np.ndarray:
        """Replace particle state at the current date without rewinding the environment."""

        if not isinstance(state, SACEnvironmentState):
            raise TypeError("state must be an SACEnvironmentState snapshot.")
        if self.global_controller is None and state.global_coefficient_history is not None:
            raise ValueError("Snapshot contains global coefficients but this model has none.")
        self.tank_state = self.tank_model.copy_state(state.tank_state)
        self.controller.restore_snapshot(state.coefficient_history)
        if self.global_controller is not None:
            self.global_controller.restore_snapshot(state.global_coefficient_history)
        if self.position >= len(self.active_indices):
            self._observation = np.zeros_like(self._observation)
        elif observation is None:
            self._observation = self._make_observation()
        else:
            self._observation = self._validated_replacement_observation(observation)
        return self._observation.copy()

    def _validated_replacement_observation(self, observation: np.ndarray) -> np.ndarray:
        values = np.asarray(observation, dtype=np.float32).reshape(-1)
        if values.shape != self._observation.shape:
            raise ValueError(
                "Replacement observation shape must match the current observation shape; "
                f"expected {self._observation.shape}, got {values.shape}."
            )
        return values.copy()

    def _make_observation(self) -> np.ndarray:
        if self.position >= len(self.active_indices):
            return np.array([], dtype=np.float32)
        raw = self.dataset.state_vector(
            self.step_index,
            storage_values=dict(self.tank_model.state_features(self.tank_state)),
            same_month_reference=self.controller.same_month_reference(),
            global_same_month_reference=(
                None
                if self.global_controller is None
                else self.global_controller.same_month_reference().reshape(-1)
            ),
            discharge_history_lags=self.config.discharge_history_lags,
            precipitation_history_lags=self.config.precipitation_history_lags,
        )
        return self.normalizer.transform(raw) if self.normalizer is not None else raw

    def _active_indices(self) -> np.ndarray:
        indices = _date_slice_indices(self.dataset.dates, self.config)
        if len(indices) == 0:
            raise ValueError("SAC environment date slice contains no monthly steps.")
        return indices

    def _same_month_precipitation_anomaly(self) -> np.ndarray:
        if self.config.same_month_max_update_rate is None or not self.controller.has_same_month_reference:
            return np.zeros(self.dataset.n_subregions, dtype=float)
        return self.precipitation_same_month_anomaly[self.step_index].copy()

    def _build_same_month_precipitation_anomaly(self) -> np.ndarray:
        anomaly = np.zeros_like(self.dataset.precipitation_matrix, dtype=float)
        if self.config.same_month_max_update_rate is None:
            return anomaly
        n_reference_years = (
            1
            if self.config.same_month_reference_mode == "previous_year"
            else self.config.same_month_reference_window_years
        )
        for step_index in range(12, len(anomaly)):
            reference_indices = [
                step_index - 12 * year_offset
                for year_offset in range(1, n_reference_years + 1)
                if step_index - 12 * year_offset >= 0
            ]
            reference = np.mean(self.dataset.precipitation_matrix[reference_indices], axis=0)
            current = self.dataset.precipitation_matrix[step_index]
            denominator = np.maximum(current + reference, self.precipitation_reference_scale)
            anomaly[step_index] = np.clip(np.abs(current - reference) / denominator, 0.0, 1.0)
        return anomaly

    def _error_scale(self, active_q: pd.Series) -> np.ndarray:
        if self.config.reward_error_scale_mode == "none":
            return np.ones(len(active_q), dtype=float)
        floor = self.q_std * float(self.config.reward_error_scale_floor_fraction)
        rolling = active_q.rolling(
            window=int(self.config.reward_error_scale_window),
            min_periods=1,
        ).std(ddof=0)
        scale = rolling.to_numpy(dtype=float)
        scale = np.where(np.isfinite(scale), scale, floor)
        return np.maximum(scale, floor)

    def _validate_error_scale_config(self) -> None:
        if self.config.reward_error_scale_mode not in {"none", "rolling_std"}:
            raise ValueError(
                "environment.reward_error_scale_mode must be 'none' or 'rolling_std'."
            )
        if int(self.config.reward_error_scale_window) <= 0:
            raise ValueError("environment.reward_error_scale_window must be positive.")
        if float(self.config.reward_error_scale_floor_fraction) <= 0:
            raise ValueError("environment.reward_error_scale_floor_fraction must be positive.")
