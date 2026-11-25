from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import date
import json
import math
from pathlib import Path
from typing import Any

from sac_karst.epikarst_matrix_conduit.constraints import validate_coefficient_bounds
from sac_karst.epikarst_matrix_conduit.structure import EMCConstraintConfig, EMCStructureConfig
from sac_karst.sac.particle_filter import ParticleFilterConfig


DEFAULT_SAME_MONTH_UPDATE_RATE = {
    "kp": 0.80,
    "kq": 0.80,
    "ku": 0.80,
    "kr": 0.80,
    "kfs": 0.80,
    "kd": 0.80,
    "ks": 0.80,
    "kf": 0.80,
    "kmq": 0.80,
    "kl": 1.00,
}

VALID_VALIDATION_SELECTION_METRICS = ("rmse", "mae", "nse", "kge")
VALID_SAME_MONTH_REFERENCE_MODES = ("previous_year", "rolling_mean")
VALID_DISCHARGE_HISTORY_LAGS = (1, 2, 3)
VALID_DISCHARGE_HISTORY_PERIODS = ("train", "validation", "test")
VALID_DISCHARGE_HISTORY_SOURCES = ("observed", "match_target")
VALID_WATER_USE_ELE_SOURCES = ("depth_mm", "volume_m3")
VALID_DISCHARGE_TARGET_MODES = ("observed", "reconstructed_no_human")
VALID_EVALUATION_MODES = ("deterministic", "particle_filter")


def _strip_jsonc_line_comments(text: str) -> str:
    """Allow full-line // comments in human-maintained JSON config files."""

    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("//")
    )


def _default_coefficient_bounds() -> dict[str, tuple[float, float]]:
    return {
        "kp": (0.0, 0.40),
        "kq": (0.005, 0.80),
        "ku": (0.01, 0.50),
        "kr": (0.40, 1.00),
        "kd": (0.0, 0.30),
        "ks": (0.005, 0.10),
        "kf": (0.30, 0.9999),
        "kmq": (0.0, 0.30),
        "kl": (0.0, 0.15),
    }


def _default_initial_storages() -> dict[str, float]:
    return {
        "Su": 14.952318108817432,
        "Ss": 154.64853260781425,
        "Sf": 2.90424419096158,
        "S": 100.0,
    }


@dataclass(frozen=True)
class SACStaticCalibrationConfig:
    """Grid-search and SLSQP settings for the fixed SAC initial center."""

    enabled: bool = True
    period_start: str = "1959-01-01"
    period_end: str = "1979-12-01"
    objective_start: str = "1964-01-01"
    objective: str = "nse"
    spinup_forcing_years: int = 5
    grid_levels: int = 10
    grid_top_k: int = 20
    grid_batch_size: int = 5000
    spinup_tolerance: float = 1e-6
    spinup_max_cycles: int = 100
    maxiter: int = 500


@dataclass(frozen=True)
class SACParameterizationConfig:
    """Broad calibration bounds, SAC bound balancing, and fixed state seeds."""

    coefficient_bounds: dict[str, tuple[float, float]] = field(
        default_factory=_default_coefficient_bounds
    )
    max_sac_bound_asymmetry_ratio: float | None = 2.0
    full_sac_bound_parameters: tuple[str, ...] = ()
    initial_storages_mm: dict[str, float] = field(default_factory=_default_initial_storages)
    natural_period_kl: float = 0.0
    static_calibration: SACStaticCalibrationConfig = field(
        default_factory=SACStaticCalibrationConfig
    )
    sac_bound_overrides: dict[str, tuple[float, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class SACDataConfig:
    """Date ranges and evaluation state handling for SAC calibration."""

    directory: str = "data"
    train_start: str = "1959-01-01"
    train_end: str = "2004-12-01"
    val_start: str = "2005-01-01"
    val_end: str = "2014-12-01"
    test_start: str = "2015-01-01"
    test_end: str = "2024-12-01"
    validation_spinup: bool = True
    excluded_replay_years: tuple[int, ...] = (1985, 1986)
    spatial_groups: dict[str, tuple[str, ...]] | None = None

    def resolve_directory(self, project_root: str | Path) -> Path:
        path = Path(self.directory)
        return path if path.is_absolute() else Path(project_root) / path


@dataclass(frozen=True)
class SACDischargeTargetConfig:
    """Discharge series used by SAC rewards, history inputs, and model selection."""

    mode: str = "observed"
    path: str | None = None
    date_column: str = "date"
    target_column: str = "Q_recon_m3s"
    actual_column: str = "Q_obs_m3s"
    evaluate_restored_actual: bool = True


@dataclass(frozen=True)
class SACTrajectoryRewardConfig:
    """Non-overlapping trajectory reward for variable n-step returns."""

    enabled: bool = False
    window_months: int = 12
    metric: str = "kge"
    weight: float = 1.0
    window_alignment: str = "calendar_year"


@dataclass(frozen=True)
class SACEvaluationConfig:
    """Shared validation/test prediction mode and particle-filter settings."""

    mode: str = "deterministic"
    particle_filter: ParticleFilterConfig = field(default_factory=ParticleFilterConfig)


@dataclass(frozen=True)
class SACEnvironmentConfig:
    """Configuration for the SAC-controlled regional tank environment."""

    start_date: str | None = None
    end_date: str | None = None
    eps: float = 1e-6
    reset_storage_noise: float = 0.1
    discharge_history_lags: tuple[int, ...] = ()
    discharge_history_lags_by_period: dict[str, tuple[int, ...]] | None = None
    discharge_history_source: str = "observed"
    precipitation_history_lags: tuple[int, ...] = ()
    observation_normalization_mode: str = "dataset"
    observation_storage_scale_fraction: float = 0.10
    water_use_ele_source: str = "volume_m3"
    water_use_ele_trend_window_months: int = 47
    same_month_reference_mode: str = "previous_year"
    same_month_reference_window_years: int = 3
    same_month_update_rate: dict[str, float] = field(
        default_factory=lambda: DEFAULT_SAME_MONTH_UPDATE_RATE.copy()
    )
    same_month_max_update_rate: dict[str, float] | None = None
    reward_error_scale_mode: str = "rolling_std"
    reward_error_scale_window: int = 12
    reward_error_scale_floor_fraction: float = 0.2
    trajectory_reward: SACTrajectoryRewardConfig = field(
        default_factory=SACTrajectoryRewardConfig
    )

@dataclass(frozen=True)
class SACAgentConfig:
    """Neural network and SAC algorithm settings."""

    actor_hidden_dims: tuple[int, ...] = (128, 128)
    critic_hidden_dims: tuple[int, ...] = (512, 512)
    actor_norm: str = "none"
    critic_norm: str = "none"
    hydro_season_weight: float = 1.0
    kl_season_weight: float = 0.0
    hydro_discharge_history_weight: float = 1.0
    hydro_precipitation_history_weight: float = 1.0
    policy_log_std_bounds: tuple[float, float] = (-5.0, -0.5)
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 1e-4
    gamma: float = 0.99
    n_step_return_horizon: int = 1
    tau: float = 0.005
    initial_alpha: float = 0.2
    automatic_entropy_tuning: bool = True
    target_entropy_mode: str = "per_region"
    target_entropy: float | None = None
    device: str = "cuda"
    n_regions: int | None = None
    area_weights: tuple[float, ...] | None = None
    discharge_history_dim: int = 0
    precipitation_history_dim: int = 0


@dataclass(frozen=True)
class SACLoopConfig:
    """Training-loop, replay-buffer, and exploration settings."""

    episodes: int = 200
    eval_interval: int = 1
    checkpoint_interval: int = 10
    random_action_steps: int = 0
    learning_starts: int = 1000
    batch_size: int = 64
    update_interval_steps: int = 1
    updates_per_step: int = 1
    replay_size: int = 20_000
    random_action_scale: float = 0.20
    early_stopping_patience: int = 50
    early_stopping_min_delta: float = 1e-4
    early_stopping_min_episodes: int = 100
    validation_selection_tolerance: float = 0.01
    validation_selection_min_episode: int = 0
    best_snapshot_min_episode: int = 100
    best_snapshot_score_tolerance: float = 0.01
    keep_best_snapshot_tables: bool = True
    keep_best_snapshot_models: bool = True
    evaluate_test_during_training: bool = True
    seed: int = 42
    verbose: bool = True


@dataclass(frozen=True)
class SACSelectionConfig:
    """Validation metric used for checkpoint selection and early stopping."""

    metric: str = "kge"
    scale_validation_amplitude: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.scale_validation_amplitude, bool):
            raise ValueError("selection.scale_validation_amplitude must be a boolean.")
        if self.scale_validation_amplitude and str(self.metric).strip().lower() != "nse":
            raise ValueError("selection.scale_validation_amplitude requires validation NSE selection.")


def normalize_archived_settings(payload: dict[str, Any]) -> dict[str, Any]:
    """Read inactive legacy fields from archived runs without enabling their experiments."""
    payload = deepcopy(payload)
    data = payload.get("data", {})
    if data.pop("include_validation_in_replay", False) is not False:
        raise ValueError("Experience replay uses the training period only.")
    selection = payload.get("selection", {})
    if selection.pop("period", "validation") != "validation":
        raise ValueError("Checkpoint selection uses validation metrics only.")
    target = payload.get("discharge_target", {})
    if target.pop("target_by_period", None) is not None:
        raise ValueError("Period-specific discharge targets are unsupported.")
    target.pop("stl", None)
    payload.get("environment", {}).pop("discharge_history_hp_lambda", None)
    return payload


@dataclass(frozen=True)
class SACTrainingConfig:
    """Top-level SAC training configuration grouped by responsibility."""

    run_name: str = "sac_training"
    selection: SACSelectionConfig = field(default_factory=SACSelectionConfig)
    model: EMCStructureConfig = field(default_factory=EMCStructureConfig)
    parameterization: SACParameterizationConfig = field(default_factory=SACParameterizationConfig)
    discharge_target: SACDischargeTargetConfig = field(default_factory=SACDischargeTargetConfig)
    evaluation: SACEvaluationConfig = field(default_factory=SACEvaluationConfig)
    data: SACDataConfig = field(default_factory=SACDataConfig)
    environment: SACEnvironmentConfig = field(default_factory=SACEnvironmentConfig)
    agent: SACAgentConfig = field(default_factory=SACAgentConfig)
    loop: SACLoopConfig = field(default_factory=SACLoopConfig)

    @classmethod
    def from_json(cls, path: str | Path) -> "SACTrainingConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.loads(_strip_jsonc_line_comments(f.read()))
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SACTrainingConfig":
        payload = normalize_archived_settings(payload)
        if payload.pop("post_evaluation", {}).get("enabled"):
            raise ValueError("Use the separate main-split evaluation script for post-training evaluation.")
        legacy_metric = payload.pop("validation_selection_metric", None)
        if legacy_metric is not None:
            selection_payload = dict(payload.get("selection", {}))
            if "metric" in selection_payload:
                raise ValueError(
                    "Use either selection.metric or legacy validation_selection_metric, not both."
                )
            selection_payload["metric"] = legacy_metric
            payload["selection"] = selection_payload
        _reject_unknown_keys(payload, cls, "SACTrainingConfig")
        defaults = cls()
        model = _model_config_from_dict(defaults.model, payload.get("model", {}))
        discharge_target = _discharge_target_config_from_dict(
            defaults.discharge_target,
            payload.get("discharge_target", {}),
        )
        environment = _environment_config_from_dict(
            defaults.environment,
            payload.get("environment", {}),
            model.action_parameter_names,
        )
        evaluation = _evaluation_config_from_dict(
            defaults.evaluation,
            payload.get("evaluation", {}),
        )
        agent = _agent_config_from_dict(defaults.agent, payload.get("agent", {}))
        if agent.n_step_return_horizon > 1 and environment.trajectory_reward.enabled:
            raise ValueError(
                "agent.n_step_return_horizon > 1 cannot be combined with "
                "environment.trajectory_reward.enabled."
            )
        return cls(
            run_name=payload.get("run_name", defaults.run_name),
            selection=_selection_config_from_dict(
                defaults.selection,
                payload.get("selection", {}),
            ),
            model=model,
            parameterization=_parameterization_config_from_dict(
                defaults.parameterization,
                payload.get("parameterization", {}),
                model,
            ),
            discharge_target=discharge_target,
            evaluation=evaluation,
            data=_data_config_from_dict(defaults.data, payload.get("data", {})),
            environment=environment,
            agent=agent,
            loop=_loop_config_from_dict(defaults.loop, payload.get("loop", {})),
        )

    @property
    def validation_selection_metric(self) -> str:
        """Compatibility alias for callers that only need the selected metric."""

        return self.selection.metric

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if not self.parameterization.sac_bound_overrides:
            payload["parameterization"].pop("sac_bound_overrides")
        payload["parameterization"]["coefficient_bounds"] = {
            name: payload["parameterization"]["coefficient_bounds"][name]
            for name in self.model.coefficient_names
        }
        payload["parameterization"]["initial_storages_mm"] = {
            name: payload["parameterization"]["initial_storages_mm"][name]
            for name in self.model.model_spec.initial_storage_names
        }
        return payload

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path


def _evaluation_config_from_dict(
    defaults: SACEvaluationConfig,
    payload: dict[str, Any],
) -> SACEvaluationConfig:
    payload = dict(payload)
    particle_filter_payload = payload.pop("particle_filter", None)
    config = _dataclass_from_dict(defaults, payload, "evaluation")
    mode = str(config.mode).strip().lower()
    if mode not in VALID_EVALUATION_MODES:
        raise ValueError(f"evaluation.mode must be one of: {', '.join(VALID_EVALUATION_MODES)}.")
    if particle_filter_payload is None:
        particle_filter = config.particle_filter
    else:
        if not isinstance(particle_filter_payload, dict):
            raise ValueError("evaluation.particle_filter must be an object.")
        allowed = {field.name for field in fields(ParticleFilterConfig)}
        unknown = sorted(set(particle_filter_payload) - allowed)
        if unknown:
            raise ValueError(f"Unknown keys in evaluation.particle_filter: {unknown}.")
        overrides = dict(particle_filter_payload)
        if "forecast_quantiles" in overrides:
            overrides["forecast_quantiles"] = tuple(overrides["forecast_quantiles"])
        particle_filter = ParticleFilterConfig(**{**asdict(config.particle_filter), **overrides})
    return SACEvaluationConfig(mode=mode, particle_filter=particle_filter)


def _parameterization_config_from_dict(
    defaults: SACParameterizationConfig,
    payload: dict[str, Any],
    model: EMCStructureConfig,
) -> SACParameterizationConfig:
    _reject_unknown_keys(payload, SACParameterizationConfig, "parameterization")
    configured_coefficient_names = model.coefficient_names
    configured_storage_names = model.model_spec.initial_storage_names
    coefficient_bounds_payload = payload.get("coefficient_bounds")
    if coefficient_bounds_payload is None:
        coefficient_bounds_payload = {
            name: defaults.coefficient_bounds[name]
            for name in configured_coefficient_names
        }
    initial_storages_payload = payload.get("initial_storages_mm")
    if initial_storages_payload is None:
        initial_storages_payload = {
            name: defaults.initial_storages_mm[name]
            for name in configured_storage_names
        }
    if not isinstance(coefficient_bounds_payload, dict):
        raise ValueError("parameterization.coefficient_bounds must be an object.")
    if not isinstance(initial_storages_payload, dict):
        raise ValueError("parameterization.initial_storages_mm must be an object.")
    _validate_exact_keys(
        coefficient_bounds_payload,
        configured_coefficient_names,
        "parameterization.coefficient_bounds",
    )
    _validate_exact_keys(
        initial_storages_payload,
        configured_storage_names,
        "parameterization.initial_storages_mm",
    )
    coefficient_bounds = {
        name: _coerce_float_pair(
            coefficient_bounds_payload[name],
            f"parameterization.coefficient_bounds.{name}",
        )
        for name in configured_coefficient_names
    }
    for name, (lower, upper) in coefficient_bounds.items():
        if not 0.0 <= lower < upper <= 1.0:
            raise ValueError(
                f"parameterization.coefficient_bounds.{name} must satisfy "
                "0 <= lower < upper <= 1."
            )
    overrides_payload = payload.get("sac_bound_overrides", defaults.sac_bound_overrides)
    if not isinstance(overrides_payload, dict):
        raise ValueError("parameterization.sac_bound_overrides must be an object.")
    invalid_overrides = sorted(set(overrides_payload) - set(configured_coefficient_names))
    if invalid_overrides:
        raise ValueError(
            "parameterization.sac_bound_overrides must contain active coefficients only; "
            f"got {invalid_overrides}."
        )
    sac_bound_overrides = {
        name: _coerce_float_pair(values, f"parameterization.sac_bound_overrides.{name}")
        for name, values in overrides_payload.items()
    }
    for name, (lower, upper) in sac_bound_overrides.items():
        if not 0.0 <= lower < upper <= 1.0:
            raise ValueError(
                f"parameterization.sac_bound_overrides.{name} must satisfy "
                "0 <= lower < upper <= 1."
            )
    max_asymmetry_payload = payload.get(
        "max_sac_bound_asymmetry_ratio",
        defaults.max_sac_bound_asymmetry_ratio,
    )
    max_sac_bound_asymmetry_ratio = (
        None if max_asymmetry_payload is None else float(max_asymmetry_payload)
    )
    if max_sac_bound_asymmetry_ratio is not None and (
        not math.isfinite(max_sac_bound_asymmetry_ratio)
        or max_sac_bound_asymmetry_ratio < 1.0
    ):
        raise ValueError(
            "parameterization.max_sac_bound_asymmetry_ratio must be null or a finite value >= 1."
        )
    full_bounds_payload = payload.get(
        "full_sac_bound_parameters",
        defaults.full_sac_bound_parameters,
    )
    if not isinstance(full_bounds_payload, (list, tuple)):
        raise ValueError("parameterization.full_sac_bound_parameters must be an array.")
    full_sac_bound_parameters = tuple(str(name) for name in full_bounds_payload)
    if len(set(full_sac_bound_parameters)) != len(full_sac_bound_parameters):
        raise ValueError("parameterization.full_sac_bound_parameters must not contain duplicates.")
    invalid_full_bounds = sorted(
        set(full_sac_bound_parameters) - set(model.hydrological_coefficient_names)
    )
    if invalid_full_bounds:
        raise ValueError(
            "parameterization.full_sac_bound_parameters must contain active hydrological "
            f"coefficients only; got {invalid_full_bounds}."
        )
    initial_storages = {
        name: float(initial_storages_payload[name])
        for name in configured_storage_names
    }
    for name, value in initial_storages.items():
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(
                f"parameterization.initial_storages_mm.{name} must be finite and non-negative."
            )
    natural_period_kl = float(payload.get("natural_period_kl", defaults.natural_period_kl))
    if not math.isfinite(natural_period_kl):
        raise ValueError("parameterization.natural_period_kl must be finite.")
    if "kl" in coefficient_bounds:
        kl_lower, kl_upper = coefficient_bounds["kl"]
        if not kl_lower <= natural_period_kl <= kl_upper:
            raise ValueError(
                "parameterization.natural_period_kl must lie within coefficient_bounds.kl."
            )
    validate_coefficient_bounds(
        coefficient_bounds,
        min_kf_minus_ks=model.constraints.min_kf_minus_ks,
    )
    static_calibration = _static_calibration_config_from_dict(
        defaults.static_calibration,
        payload.get("static_calibration", {}),
    )
    return SACParameterizationConfig(
        coefficient_bounds=coefficient_bounds,
        sac_bound_overrides=sac_bound_overrides,
        max_sac_bound_asymmetry_ratio=max_sac_bound_asymmetry_ratio,
        full_sac_bound_parameters=full_sac_bound_parameters,
        initial_storages_mm=initial_storages,
        natural_period_kl=natural_period_kl,
        static_calibration=static_calibration,
    )


def _static_calibration_config_from_dict(
    defaults: SACStaticCalibrationConfig,
    payload: dict[str, Any],
) -> SACStaticCalibrationConfig:
    config = _dataclass_from_dict(defaults, payload, "parameterization.static_calibration")
    if not isinstance(config.enabled, bool):
        raise ValueError("parameterization.static_calibration.enabled must be a boolean.")
    start = _month_start(config.period_start, "parameterization.static_calibration.period_start")
    end = _month_start(config.period_end, "parameterization.static_calibration.period_end")
    objective_start = _month_start(
        config.objective_start,
        "parameterization.static_calibration.objective_start",
    )
    if start > end:
        raise ValueError(
            "parameterization.static_calibration.period_start must not be after period_end."
        )
    if not start <= objective_start <= end:
        raise ValueError(
            "parameterization.static_calibration.objective_start must fall within "
            "period_start and period_end."
        )
    objective = str(config.objective).strip().lower()
    if objective not in {"rmse", "nse", "kge"}:
        raise ValueError(
            "parameterization.static_calibration.objective must be 'rmse', 'nse', or 'kge'."
        )
    integer_fields = {
        "spinup_forcing_years": (int(config.spinup_forcing_years), 1),
        "grid_levels": (int(config.grid_levels), 2),
        "grid_top_k": (int(config.grid_top_k), 1),
        "grid_batch_size": (int(config.grid_batch_size), 1),
        "spinup_max_cycles": (int(config.spinup_max_cycles), 1),
        "maxiter": (int(config.maxiter), 1),
    }
    for name, (value, minimum) in integer_fields.items():
        if value < minimum:
            raise ValueError(
                f"parameterization.static_calibration.{name} must be at least {minimum}."
            )
    start_date = date.fromisoformat(start)
    end_date = date.fromisoformat(end)
    period_months = (end_date.year - start_date.year) * 12 + end_date.month - start_date.month + 1
    spinup_forcing_months = integer_fields["spinup_forcing_years"][0] * 12
    if spinup_forcing_months > period_months:
        raise ValueError(
            "parameterization.static_calibration.spinup_forcing_years exceeds the "
            "configured calibration period."
        )
    spinup_tolerance = float(config.spinup_tolerance)
    if not math.isfinite(spinup_tolerance) or spinup_tolerance <= 0.0:
        raise ValueError(
            "parameterization.static_calibration.spinup_tolerance must be finite and positive."
        )
    return SACStaticCalibrationConfig(
        enabled=config.enabled,
        period_start=start,
        period_end=end,
        objective_start=objective_start,
        objective=objective,
        spinup_forcing_years=integer_fields["spinup_forcing_years"][0],
        grid_levels=integer_fields["grid_levels"][0],
        grid_top_k=integer_fields["grid_top_k"][0],
        grid_batch_size=integer_fields["grid_batch_size"][0],
        spinup_tolerance=spinup_tolerance,
        spinup_max_cycles=integer_fields["spinup_max_cycles"][0],
        maxiter=integer_fields["maxiter"][0],
    )


def _agent_config_from_dict(defaults: SACAgentConfig, payload: dict[str, Any]) -> SACAgentConfig:
    config = _dataclass_from_dict(defaults, payload, "agent")
    actor_hidden_dims = tuple(int(value) for value in config.actor_hidden_dims)
    critic_hidden_dims = tuple(int(value) for value in config.critic_hidden_dims)
    actor_norm = _normalize_norm_name(config.actor_norm, "agent.actor_norm")
    critic_norm = _normalize_norm_name(config.critic_norm, "agent.critic_norm")
    hydro_season_weight = float(config.hydro_season_weight)
    if not math.isfinite(hydro_season_weight) or hydro_season_weight < 0.0:
        raise ValueError("agent.hydro_season_weight must be a finite non-negative value.")
    kl_season_weight = float(config.kl_season_weight)
    if not math.isfinite(kl_season_weight) or kl_season_weight < 0.0:
        raise ValueError("agent.kl_season_weight must be a finite non-negative value.")
    hydro_discharge_history_weight = float(config.hydro_discharge_history_weight)
    if not math.isfinite(hydro_discharge_history_weight) or hydro_discharge_history_weight < 0.0:
        raise ValueError("agent.hydro_discharge_history_weight must be a finite non-negative value.")
    hydro_precipitation_history_weight = float(config.hydro_precipitation_history_weight)
    if not math.isfinite(hydro_precipitation_history_weight) or hydro_precipitation_history_weight < 0.0:
        raise ValueError("agent.hydro_precipitation_history_weight must be a finite non-negative value.")
    policy_log_std_bounds = _coerce_float_pair(config.policy_log_std_bounds, "agent.policy_log_std_bounds")
    if policy_log_std_bounds[0] >= policy_log_std_bounds[1]:
        raise ValueError("agent.policy_log_std_bounds must satisfy lower < upper.")
    area_weights = None if config.area_weights is None else tuple(float(value) for value in config.area_weights)
    discharge_history_dim = int(config.discharge_history_dim)
    if discharge_history_dim < 0:
        raise ValueError("agent.discharge_history_dim must be non-negative.")
    precipitation_history_dim = int(config.precipitation_history_dim)
    if precipitation_history_dim < 0:
        raise ValueError("agent.precipitation_history_dim must be non-negative.")
    n_step_return_horizon = int(config.n_step_return_horizon)
    if n_step_return_horizon <= 0:
        raise ValueError("agent.n_step_return_horizon must be positive.")
    return SACAgentConfig(
        actor_hidden_dims=actor_hidden_dims,
        critic_hidden_dims=critic_hidden_dims,
        actor_norm=actor_norm,
        critic_norm=critic_norm,
        hydro_season_weight=hydro_season_weight,
        kl_season_weight=kl_season_weight,
        hydro_discharge_history_weight=hydro_discharge_history_weight,
        hydro_precipitation_history_weight=hydro_precipitation_history_weight,
        policy_log_std_bounds=policy_log_std_bounds,
        actor_lr=config.actor_lr,
        critic_lr=config.critic_lr,
        alpha_lr=config.alpha_lr,
        gamma=config.gamma,
        n_step_return_horizon=n_step_return_horizon,
        tau=config.tau,
        initial_alpha=config.initial_alpha,
        automatic_entropy_tuning=config.automatic_entropy_tuning,
        target_entropy_mode=config.target_entropy_mode,
        target_entropy=config.target_entropy,
        device=config.device,
        n_regions=config.n_regions,
        area_weights=area_weights,
        discharge_history_dim=discharge_history_dim,
        precipitation_history_dim=precipitation_history_dim,
    )


def _data_config_from_dict(defaults: SACDataConfig, payload: dict[str, Any]) -> SACDataConfig:
    payload = dict(payload)
    groups_payload = payload.pop("spatial_groups", None)
    config = _dataclass_from_dict(defaults, payload, "data")
    if not isinstance(config.directory, str) or not config.directory.strip():
        raise ValueError("data.directory must be a non-empty path string.")
    spatial_groups = _spatial_groups_from_dict(groups_payload)
    return replace(
        config,
        excluded_replay_years=tuple(int(year) for year in config.excluded_replay_years),
        spatial_groups=spatial_groups,
    )


def _selection_config_from_dict(
    defaults: SACSelectionConfig,
    payload: dict[str, Any],
) -> SACSelectionConfig:
    config = _dataclass_from_dict(defaults, payload, "selection")
    return SACSelectionConfig(
        metric=_validation_selection_metric(config.metric),
        scale_validation_amplitude=config.scale_validation_amplitude,
    )


def _spatial_groups_from_dict(
    payload: object,
) -> dict[str, tuple[str, ...]] | None:
    if payload is None:
        return None
    if not isinstance(payload, dict) or not payload:
        raise ValueError("data.spatial_groups must be a non-empty object or null.")
    groups: dict[str, tuple[str, ...]] = {}
    assigned_codes: set[str] = set()
    for raw_name, raw_codes in payload.items():
        name = str(raw_name).strip()
        if not name:
            raise ValueError("data.spatial_groups names must not be empty.")
        if not isinstance(raw_codes, (list, tuple)) or not raw_codes:
            raise ValueError(
                f"data.spatial_groups.{name} must be a non-empty array of source-region codes."
            )
        codes = tuple(str(code).strip() for code in raw_codes)
        if any(not code for code in codes) or len(set(codes)) != len(codes):
            raise ValueError(
                f"data.spatial_groups.{name} must contain unique non-empty source-region codes."
            )
        duplicate_codes = assigned_codes.intersection(codes)
        if duplicate_codes:
            raise ValueError(
                "data.spatial_groups source regions may belong to only one group; "
                f"duplicates: {sorted(duplicate_codes)}."
            )
        groups[name] = codes
        assigned_codes.update(codes)
    return groups


def _discharge_target_config_from_dict(
    defaults: SACDischargeTargetConfig,
    payload: dict[str, Any],
) -> SACDischargeTargetConfig:
    payload = dict(payload)
    config = _dataclass_from_dict(defaults, payload, "discharge_target")
    mode = str(config.mode).strip().lower()
    if mode not in VALID_DISCHARGE_TARGET_MODES:
        allowed = ", ".join(VALID_DISCHARGE_TARGET_MODES)
        raise ValueError(f"discharge_target.mode must be one of: {allowed}.")
    if mode == "reconstructed_no_human" and not config.path:
        raise ValueError("discharge_target.path is required for reconstructed_no_human mode.")
    for field_name in ("date_column", "target_column", "actual_column"):
        if not str(getattr(config, field_name)).strip():
            raise ValueError(f"discharge_target.{field_name} must not be empty.")
    if not isinstance(config.evaluate_restored_actual, bool):
        raise ValueError("discharge_target.evaluate_restored_actual must be a boolean.")
    return replace(config, mode=mode)


def _normalize_norm_name(value: str, field_name: str) -> str:
    norm = str(value).strip().lower()
    if norm not in {"none", "layernorm"}:
        raise ValueError(f"{field_name} must be 'none' or 'layernorm'.")
    return norm


def _loop_config_from_dict(defaults: SACLoopConfig, payload: dict[str, Any]) -> SACLoopConfig:
    payload = dict(payload)
    payload.pop("keep_best_snapshot_figures", None)  # Present in historical training configurations.
    config = _dataclass_from_dict(defaults, payload, "loop")
    random_action_steps = int(config.random_action_steps)
    learning_starts = int(config.learning_starts)
    update_interval_steps = int(config.update_interval_steps)
    early_stopping_patience = int(config.early_stopping_patience)
    early_stopping_min_delta = float(config.early_stopping_min_delta)
    early_stopping_min_episodes = int(config.early_stopping_min_episodes)
    validation_selection_tolerance = float(config.validation_selection_tolerance)
    validation_selection_min_episode = int(config.validation_selection_min_episode)
    best_snapshot_min_episode = int(config.best_snapshot_min_episode)
    best_snapshot_score_tolerance = float(config.best_snapshot_score_tolerance)
    if not isinstance(config.evaluate_test_during_training, bool):
        raise ValueError("loop.evaluate_test_during_training must be a boolean.")
    if random_action_steps < 0:
        raise ValueError("loop.random_action_steps must be non-negative.")
    if learning_starts < 0:
        raise ValueError("loop.learning_starts must be non-negative.")
    if update_interval_steps <= 0:
        raise ValueError("loop.update_interval_steps must be positive.")
    if early_stopping_patience < 0:
        raise ValueError("loop.early_stopping_patience must be non-negative.")
    if early_stopping_min_delta < 0:
        raise ValueError("loop.early_stopping_min_delta must be non-negative.")
    if early_stopping_min_episodes < 0:
        raise ValueError("loop.early_stopping_min_episodes must be non-negative.")
    if validation_selection_tolerance < 0:
        raise ValueError("loop.validation_selection_tolerance must be non-negative.")
    if validation_selection_min_episode < 0:
        raise ValueError("loop.validation_selection_min_episode must be non-negative.")
    if best_snapshot_min_episode < 0:
        raise ValueError("loop.best_snapshot_min_episode must be non-negative.")
    if best_snapshot_score_tolerance < 0:
        raise ValueError("loop.best_snapshot_score_tolerance must be non-negative.")
    return replace(
        config,
        random_action_steps=random_action_steps,
        learning_starts=learning_starts,
        update_interval_steps=update_interval_steps,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        early_stopping_min_episodes=early_stopping_min_episodes,
        validation_selection_tolerance=validation_selection_tolerance,
        validation_selection_min_episode=validation_selection_min_episode,
        best_snapshot_min_episode=best_snapshot_min_episode,
        best_snapshot_score_tolerance=best_snapshot_score_tolerance,
    )


def _model_config_from_dict(
    defaults: EMCStructureConfig,
    payload: dict[str, Any],
) -> EMCStructureConfig:
    model_type = str(payload.get("type", "emc")).strip().lower()
    if model_type != "emc":
        raise ValueError("This reproduction uses model.type='emc'.")
    payload = {key: value for key, value in payload.items() if key != "type"}
    if "use_delayed_concentrated_recharge" in payload and not isinstance(
        payload["use_delayed_concentrated_recharge"], bool
    ):
        raise ValueError("model.use_delayed_concentrated_recharge must be a boolean.")
    if "use_direct_matrix_discharge" in payload and not isinstance(
        payload["use_direct_matrix_discharge"], bool
    ):
        raise ValueError("model.use_direct_matrix_discharge must be a boolean.")
    if "use_net_loss" in payload and not isinstance(
        payload["use_net_loss"], bool
    ):
        raise ValueError("model.use_net_loss must be a boolean.")
    constraints_payload = payload.pop("constraints", None)
    config = _dataclass_from_dict(defaults, payload, "model")
    constraints = defaults.constraints
    if constraints_payload is not None:
        if not isinstance(constraints_payload, dict):
            raise ValueError("model.constraints must be an object.")
        constraints = _dataclass_from_dict(
            constraints,
            constraints_payload,
            "model.constraints",
        )
    return EMCStructureConfig(
        use_delayed_concentrated_recharge=config.use_delayed_concentrated_recharge,
        use_direct_matrix_discharge=config.use_direct_matrix_discharge,
        use_net_loss=config.use_net_loss,
        upper_tank_update_order=config.upper_tank_update_order,
        constraints=EMCConstraintConfig(
            min_kf_minus_ks=constraints.min_kf_minus_ks,
        ),
    )


def _environment_config_from_dict(
    defaults: SACEnvironmentConfig,
    payload: dict[str, Any],
    coefficient_names: tuple[str, ...],
) -> SACEnvironmentConfig:
    payload = dict(payload)
    trajectory_reward_payload = payload.pop("trajectory_reward", None)
    discharge_history_lags_by_period_payload = payload.pop(
        "discharge_history_lags_by_period",
        None,
    )
    config = _dataclass_from_dict(defaults, payload, "environment")
    reset_storage_noise = float(config.reset_storage_noise)
    discharge_history_lags = tuple(int(lag) for lag in config.discharge_history_lags)
    discharge_history_source = str(config.discharge_history_source).strip().lower()
    precipitation_history_lags = tuple(int(lag) for lag in config.precipitation_history_lags)
    observation_normalization_mode = str(config.observation_normalization_mode).strip().lower()
    observation_storage_scale_fraction = float(config.observation_storage_scale_fraction)
    water_use_ele_source = str(config.water_use_ele_source).strip().lower()
    water_use_ele_trend_window_months = int(config.water_use_ele_trend_window_months)
    trajectory_reward = _trajectory_reward_config_from_dict(
        config.trajectory_reward,
        trajectory_reward_payload,
    )
    reward_error_scale_mode = str(config.reward_error_scale_mode)
    reward_error_scale_window = int(config.reward_error_scale_window)
    reward_error_scale_floor_fraction = float(config.reward_error_scale_floor_fraction)
    same_month_reference_mode = str(config.same_month_reference_mode).strip().lower()
    same_month_reference_window_years = int(config.same_month_reference_window_years)
    configured_update_rate = {str(k): float(v) for k, v in config.same_month_update_rate.items()}
    same_month_update_rate = {
        name: configured_update_rate.get(name, DEFAULT_SAME_MONTH_UPDATE_RATE[name])
        for name in coefficient_names
    }
    same_month_max_update_rate = (
        None
        if config.same_month_max_update_rate is None
        else {str(k): float(v) for k, v in config.same_month_max_update_rate.items()}
    )
    if reset_storage_noise < 0:
        raise ValueError("environment.reset_storage_noise must be non-negative.")
    _validate_discharge_history_lags(discharge_history_lags, "environment.discharge_history_lags")
    if discharge_history_source not in VALID_DISCHARGE_HISTORY_SOURCES:
        allowed = ", ".join(VALID_DISCHARGE_HISTORY_SOURCES)
        raise ValueError(
            "environment.discharge_history_source must be one of: "
            f"{allowed}."
        )
    if water_use_ele_source not in VALID_WATER_USE_ELE_SOURCES:
        allowed = ", ".join(VALID_WATER_USE_ELE_SOURCES)
        raise ValueError(f"environment.water_use_ele_source must be one of: {allowed}.")
    if (
        water_use_ele_trend_window_months <= 12
        or water_use_ele_trend_window_months % 2 == 0
    ):
        raise ValueError(
            "environment.water_use_ele_trend_window_months must be an odd integer greater than 12."
        )
    discharge_history_lags_by_period = _discharge_history_lags_by_period_from_dict(
        discharge_history_lags_by_period_payload,
    )
    if len(set(precipitation_history_lags)) != len(precipitation_history_lags):
        raise ValueError("environment.precipitation_history_lags must not contain duplicates.")
    if tuple(sorted(precipitation_history_lags)) != precipitation_history_lags:
        raise ValueError("environment.precipitation_history_lags must be sorted.")
    if any(lag <= 0 for lag in precipitation_history_lags):
        raise ValueError("environment.precipitation_history_lags must contain positive integers.")
    if observation_normalization_mode not in {"dataset", "physical"}:
        raise ValueError(
            "environment.observation_normalization_mode must be 'dataset' or 'physical'."
        )
    if not math.isfinite(observation_storage_scale_fraction) or observation_storage_scale_fraction <= 0:
        raise ValueError(
            "environment.observation_storage_scale_fraction must be finite and positive."
        )
    if reward_error_scale_mode not in {"none", "rolling_std"}:
        raise ValueError(
            "environment.reward_error_scale_mode must be 'none' or 'rolling_std'."
        )
    if reward_error_scale_window <= 0:
        raise ValueError("environment.reward_error_scale_window must be positive.")
    if reward_error_scale_floor_fraction <= 0:
        raise ValueError("environment.reward_error_scale_floor_fraction must be positive.")
    if same_month_reference_mode not in VALID_SAME_MONTH_REFERENCE_MODES:
        allowed = ", ".join(VALID_SAME_MONTH_REFERENCE_MODES)
        raise ValueError(f"environment.same_month_reference_mode must be one of: {allowed}.")
    if same_month_reference_window_years <= 0:
        raise ValueError("environment.same_month_reference_window_years must be positive.")
    _validate_named_float_dict(
        same_month_update_rate,
        coefficient_names,
        "environment.same_month_update_rate",
        allow_zero=True,
        maximum=1.0,
    )
    if same_month_max_update_rate is not None:
        _validate_named_float_dict(
            same_month_max_update_rate,
            coefficient_names,
            "environment.same_month_max_update_rate",
            allow_zero=True,
            maximum=1.0,
        )
        below_base = sorted(
            name
            for name in coefficient_names
            if same_month_max_update_rate[name] < same_month_update_rate[name]
        )
        if below_base:
            raise ValueError(
                "environment.same_month_max_update_rate must be greater than or equal to "
                f"same_month_update_rate for: {below_base}."
            )
    return replace(
        config,
        reset_storage_noise=reset_storage_noise,
        discharge_history_lags=discharge_history_lags,
        discharge_history_lags_by_period=discharge_history_lags_by_period,
        discharge_history_source=discharge_history_source,
        precipitation_history_lags=precipitation_history_lags,
        observation_normalization_mode=observation_normalization_mode,
        observation_storage_scale_fraction=observation_storage_scale_fraction,
        water_use_ele_source=water_use_ele_source,
        water_use_ele_trend_window_months=water_use_ele_trend_window_months,
        trajectory_reward=trajectory_reward,
        same_month_reference_mode=same_month_reference_mode,
        same_month_reference_window_years=same_month_reference_window_years,
        same_month_update_rate=same_month_update_rate,
        same_month_max_update_rate=same_month_max_update_rate,
        reward_error_scale_mode=reward_error_scale_mode,
        reward_error_scale_window=reward_error_scale_window,
        reward_error_scale_floor_fraction=reward_error_scale_floor_fraction,
    )


def _trajectory_reward_config_from_dict(
    defaults: SACTrajectoryRewardConfig,
    payload: object,
) -> SACTrajectoryRewardConfig:
    if payload is None:
        return defaults
    if not isinstance(payload, dict):
        raise ValueError("environment.trajectory_reward must be an object.")
    config = _dataclass_from_dict(
        defaults,
        payload,
        "environment.trajectory_reward",
    )
    if not isinstance(config.enabled, bool):
        raise ValueError("environment.trajectory_reward.enabled must be a boolean.")
    window_months = int(config.window_months)
    metric = str(config.metric).strip().lower()
    weight = float(config.weight)
    window_alignment = str(config.window_alignment).strip().lower()
    if window_months != 12:
        raise ValueError("environment.trajectory_reward.window_months must be 12.")
    if metric != "kge":
        raise ValueError("environment.trajectory_reward.metric must be 'kge'.")
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError("environment.trajectory_reward.weight must be finite and non-negative.")
    if window_alignment != "calendar_year":
        raise ValueError(
            "environment.trajectory_reward.window_alignment must be 'calendar_year'."
        )
    return SACTrajectoryRewardConfig(
        enabled=config.enabled,
        window_months=window_months,
        metric=metric,
        weight=weight,
        window_alignment=window_alignment,
    )


def _discharge_history_lags_by_period_from_dict(
    payload: object,
) -> dict[str, tuple[int, ...]] | None:
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ValueError("environment.discharge_history_lags_by_period must be an object or null.")
    _validate_exact_keys(
        payload,
        VALID_DISCHARGE_HISTORY_PERIODS,
        "environment.discharge_history_lags_by_period",
    )
    resolved = {
        period: tuple(int(lag) for lag in payload[period])
        for period in VALID_DISCHARGE_HISTORY_PERIODS
    }
    for period, lags in resolved.items():
        _validate_discharge_history_lags(
            lags,
            f"environment.discharge_history_lags_by_period.{period}",
        )
    dimensions = {len(lags) for lags in resolved.values()}
    if len(dimensions) != 1:
        raise ValueError(
            "environment.discharge_history_lags_by_period must use the same number "
            "of flow-input slots for train, validation, and test."
        )
    return resolved


def _validate_discharge_history_lags(lags: tuple[int, ...], section: str) -> None:
    if len(set(lags)) != len(lags):
        raise ValueError(f"{section} must not contain duplicates.")
    if tuple(sorted(lags)) != lags:
        raise ValueError(f"{section} must be sorted.")
    invalid_lags = sorted(set(lags) - set(VALID_DISCHARGE_HISTORY_LAGS))
    if invalid_lags:
        raise ValueError(
            f"{section} may only contain {VALID_DISCHARGE_HISTORY_LAGS}; got {invalid_lags}."
        )


def _optional_month_start(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    try:
        parsed = date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{field_name} must use YYYY-MM-DD format.") from exc
    if parsed.day != 1:
        raise ValueError(f"{field_name} must be the first day of a month.")
    return parsed.isoformat()


def _month_start(value: str, field_name: str) -> str:
    resolved = _optional_month_start(value, field_name)
    if resolved is None:
        raise ValueError(f"{field_name} must not be null.")
    return resolved


def _validate_exact_keys(values: dict, expected_keys, section: str) -> None:
    expected = tuple(expected_keys)
    missing = sorted(set(expected) - set(values))
    extra = sorted(set(values) - set(expected))
    if missing or extra:
        raise ValueError(
            f"{section} keys must match {expected}; missing={missing}, extra={extra}."
        )


def _validate_named_float_dict(
    values: dict[str, float],
    expected_keys: tuple[str, ...],
    section: str,
    *,
    allow_zero: bool = False,
    maximum: float | None = None,
) -> None:
    missing = sorted(set(expected_keys) - set(values))
    extra = sorted(set(values) - set(expected_keys))
    if missing or extra:
        raise ValueError(f"{section} keys must match {expected_keys}; missing={missing}, extra={extra}.")
    for key, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"{section}.{key} must be finite.")
        if value < 0 or (value == 0 and not allow_zero):
            qualifier = "non-negative" if allow_zero else "positive"
            raise ValueError(f"{section}.{key} must be {qualifier}.")
        if maximum is not None and value > maximum:
            raise ValueError(f"{section}.{key} must be at most {maximum}.")


def _validation_selection_metric(value: str) -> str:
    metric = str(value).strip().lower()
    if metric not in VALID_VALIDATION_SELECTION_METRICS:
        allowed = ", ".join(VALID_VALIDATION_SELECTION_METRICS)
        raise ValueError(f"validation_selection_metric must be one of: {allowed}. Got {value!r}.")
    return metric


def _dataclass_from_dict(defaults, payload: dict[str, Any], section: str):
    if not isinstance(payload, dict):
        raise TypeError(f"{section} config must be an object.")
    _reject_unknown_keys(payload, type(defaults), section)
    return replace(defaults, **payload)


def _reject_unknown_keys(payload: dict[str, Any], cls, section: str) -> None:
    allowed = {field.name for field in fields(cls)}
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"Unknown {section} config field(s): {', '.join(unknown)}")


def _coerce_float_pair(values, section: str) -> tuple[float, float]:
    try:
        pair = tuple(float(value) for value in values)
    except TypeError as exc:
        raise TypeError(f"{section} must be a two-number sequence.") from exc
    if len(pair) != 2:
        raise ValueError(f"{section} must contain exactly two values.")
    if not all(math.isfinite(value) for value in pair):
        raise ValueError(f"{section} values must be finite.")
    return pair
