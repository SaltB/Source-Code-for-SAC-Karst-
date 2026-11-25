from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sac_karst.sac.config import (
    SACDischargeTargetConfig,
    SACParameterizationConfig,
)
from sac_karst.sac.features import (
    SACFeatureDataset,
    load_feature_dataset_from_project,
)
from sac_karst.epikarst_matrix_conduit.parameters import EMCParameters
from sac_karst.epikarst_matrix_conduit.structure import EMCStructureConfig
from sac_karst.epikarst_matrix_conduit.constraints import (
    validate_coefficient_bounds,
    validate_step_parameters,
)
from sac_karst.sac.calibration import InitialCenterCalibration
from sac_karst.sac.emc_static_calibration import (
    calibrate_emc_initial_center,
)


@dataclass(frozen=True)
class ParameterRange:
    lower: float
    upper: float


@dataclass(frozen=True)
class SACParameterization:
    """Resolved SAC coefficient centers, hard bounds, and initial tank states."""

    initial_coefficients: dict[str, float]
    initial_storages_mm: dict[str, float]
    bounds: dict[str, ParameterRange]
    search_bounds: dict[str, ParameterRange]
    structure: EMCStructureConfig
    calibration: InitialCenterCalibration

    def __getattr__(self, name: str) -> float:
        if name.endswith("0") and name[:-1] in self.initial_coefficients:
            return self.initial_coefficients[name[:-1]]
        raise AttributeError(name)

    def summary_frame(self) -> pd.DataFrame:
        rows = [
            (
                name,
                self.initial_coefficients[name],
                self.search_bounds[name].lower,
                self.search_bounds[name].upper,
                self.bounds[name].lower,
                self.bounds[name].upper,
                _bound_side_ratio(
                    self.initial_coefficients[name],
                    self.search_bounds[name],
                ),
                _bound_side_ratio(
                    self.initial_coefficients[name],
                    self.bounds[name],
                ),
                self.bounds[name] != self.search_bounds[name],
                "",
            )
            for name in self.structure.action_parameter_names
        ]
        storage_names = list(self.structure.model_spec.initial_storage_names)
        rows.extend(
            (
                name,
                self.initial_storages_mm[name],
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                False,
                "mm",
            )
            for name in storage_names
        )
        return pd.DataFrame(
            rows,
            columns=[
                "name",
                "initial",
                "search_lower",
                "search_upper",
                "sac_lower",
                "sac_upper",
                "search_side_ratio",
                "sac_side_ratio",
                "bound_adjusted",
                "unit",
            ],
        )


def build_sac_parameterization(
    dataset: SACFeatureDataset,
    config: SACParameterizationConfig,
    structure: EMCStructureConfig,
) -> SACParameterization:
    if dataset.structure != structure:
        raise ValueError(
            f"Dataset and parameterization structures differ: {dataset.structure} != {structure}."
        )
    search_bounds: dict[str, ParameterRange] = {
        name: ParameterRange(*config.coefficient_bounds[name])
        for name in structure.coefficient_names
    }
    precipitation = pd.Series(
        dataset.mean_precipitation_array,
        index=dataset.dates,
        name="precipitation_mm",
    )
    initial_coefficients = {
        name: 0.0 for name in ("kp", "ku", "kr", "kd", "ks", "kf", "kmq", "kl")
    }
    initial_coefficients.update(
        {
            name: float(np.mean(config.coefficient_bounds[name]))
            for name in structure.hydrological_coefficient_names
        }
    )
    initial_coefficients["kl"] = (
        float(config.natural_period_kl)
        if structure.use_net_loss
        else 0.0
    )
    if not structure.use_delayed_concentrated_recharge:
        initial_coefficients["kd"] = 0.0
    if not structure.use_direct_matrix_discharge:
        initial_coefficients["kmq"] = 0.0
    seed = _CalibrationSeed(
        initial_coefficients=initial_coefficients,
        initial_storages_mm=dict(config.initial_storages_mm),
        structure=structure,
    )
    calibration = calibrate_emc_initial_center(
        seed,
        precipitation,
        dataset.q_target_m3s,
        config.static_calibration,
        config.coefficient_bounds,
        area_km2=float(np.sum(dataset.areas_km2)),
    )
    if calibration.values:
        for name in structure.hydrological_coefficient_names:
            initial_coefficients[name] = float(calibration.values[name])
    resolved_storages = dict(config.initial_storages_mm)
    if calibration.values:
        for name in resolved_storages:
            resolved_storages[name] = float(calibration.values[name])
    bounds = _resolve_sac_bounds(
        search_bounds,
        initial_coefficients,
        structure,
        config.max_sac_bound_asymmetry_ratio,
        full_bound_parameters=config.full_sac_bound_parameters,
    )
    for name, (lower, upper) in config.sac_bound_overrides.items():
        if name not in structure.coefficient_names:
            raise ValueError(f"SAC bound override is not an active coefficient: {name!r}.")
        center = initial_coefficients[name]
        if not 0.0 <= lower < upper <= 1.0 or not lower <= center <= upper:
            raise ValueError(
                f"SAC bound override for {name} must be an increasing range in [0, 1] "
                f"containing its initial center {center:g}; got [{lower}, {upper}]."
            )
        bounds[name] = ParameterRange(lower, upper)

    if config.sac_bound_overrides:
        validate_coefficient_bounds(
            {name: (bound.lower, bound.upper) for name, bound in bounds.items()},
            min_kf_minus_ks=structure.constraints.min_kf_minus_ks,
        )

    resolved = SACParameterization(
        initial_coefficients=initial_coefficients,
        initial_storages_mm=resolved_storages,
        bounds=bounds,
        search_bounds=search_bounds,
        structure=structure,
        calibration=calibration,
    )
    validate_step_parameters(
        EMCParameters(
            **{
                name: resolved.initial_coefficients.get(name, 0.0)
                for name in ("kp", "ku", "kr", "kd", "ks", "kf", "kmq", "kl")
            }
        ),
        min_kf_minus_ks=structure.constraints.min_kf_minus_ks,
    )
    return resolved


def _resolve_sac_bounds(
    search_bounds: dict[str, ParameterRange],
    initial_coefficients: dict[str, float],
    structure: EMCStructureConfig,
    max_asymmetry_ratio: float | None,
    *,
    full_bound_parameters: tuple[str, ...] = (),
    boundary_tolerance: float = 1e-6,
) -> dict[str, ParameterRange]:
    resolved = dict(search_bounds)
    if max_asymmetry_ratio is None:
        return resolved

    ratio_limit = float(max_asymmetry_ratio)
    full_bounds = set(full_bound_parameters)
    for name in structure.hydrological_coefficient_names:
        if name in full_bounds:
            continue
        value_range = search_bounds[name]
        center = float(initial_coefficients[name])
        lower_distance = center - value_range.lower
        upper_distance = value_range.upper - center
        if lower_distance < 0.0 or upper_distance < 0.0:
            raise ValueError(
                f"Initial coefficient {name}={center} lies outside its search bounds "
                f"[{value_range.lower}, {value_range.upper}]."
            )
        if lower_distance <= boundary_tolerance or upper_distance <= boundary_tolerance:
            continue
        lower = value_range.lower
        upper = value_range.upper
        if upper_distance > ratio_limit * lower_distance:
            upper = center + ratio_limit * lower_distance
        elif lower_distance > ratio_limit * upper_distance:
            lower = center - ratio_limit * upper_distance
        resolved[name] = ParameterRange(float(lower), float(upper))
    return resolved


def _bound_side_ratio(center: float, value_range: ParameterRange) -> float:
    lower_distance = float(center) - value_range.lower
    upper_distance = value_range.upper - float(center)
    smaller = min(lower_distance, upper_distance)
    if smaller <= 1e-12:
        return np.inf
    return max(lower_distance, upper_distance) / smaller


_PROJECT_PARAMETERIZATION_CACHE: dict[tuple[str, str, str, str, str], SACParameterization] = {}


def build_sac_parameterization_from_project(
    data_dir: str | Path,
    config: SACParameterizationConfig,
    structure: EMCStructureConfig,
    discharge_target: SACDischargeTargetConfig | None = None,
    spatial_groups: dict[str, tuple[str, ...]] | None = None,
) -> SACParameterization:
    resolved_data_dir = str(Path(data_dir).resolve())
    config_key = json.dumps(asdict(config), sort_keys=True)
    structure_key = json.dumps(asdict(structure), sort_keys=True)
    target = discharge_target or SACDischargeTargetConfig()
    target_key = json.dumps(asdict(target), sort_keys=True)
    spatial_groups_key = json.dumps(spatial_groups, sort_keys=True)
    key = (
        resolved_data_dir,
        config_key,
        structure_key,
        target_key,
        spatial_groups_key,
    )
    if key not in _PROJECT_PARAMETERIZATION_CACHE:
        dataset = load_feature_dataset_from_project(
            resolved_data_dir,
            structure=structure,
            discharge_target=target,
            spatial_groups=spatial_groups,
        )
        _PROJECT_PARAMETERIZATION_CACHE[key] = build_sac_parameterization(
            dataset,
            config,
            structure,
        )
    return _PROJECT_PARAMETERIZATION_CACHE[key]


@dataclass(frozen=True)
class _CalibrationSeed:
    initial_coefficients: dict[str, float]
    initial_storages_mm: dict[str, float]
    structure: EMCStructureConfig

    @property
    def su0(self) -> float:
        return self.initial_storages_mm["Su"]

    @property
    def ss0(self) -> float:
        return self.initial_storages_mm["Ss"]

    @property
    def sf0(self) -> float:
        return self.initial_storages_mm["Sf"]

    def __getattr__(self, name: str) -> float:
        if name.endswith("0") and name[:-1] in self.initial_coefficients:
            return self.initial_coefficients[name[:-1]]
        raise AttributeError(name)
