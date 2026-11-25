from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from sac_karst.sac.config import SACStaticCalibrationConfig
from sac_karst.sac.calibration import InitialCenterCalibration
from sac_karst.epikarst_matrix_conduit.dynamics import emc_tank_step
from sac_karst.epikarst_matrix_conduit.parameters import StepParameters
from sac_karst.epikarst_matrix_conduit.structure import EMCStructureConfig
from sac_karst.epikarst_matrix_conduit.units import mm_month_to_m3s
from sac_karst.epikarst_matrix_conduit.constraints import (
    coefficient_matrix_feasible_mask,
    make_slsqp_constraints,
    validate_step_parameters,
)


CANONICAL_COEFFICIENTS = ("kp", "ku", "kr", "kd", "ks", "kf", "kmq")
STORAGES = ("Su", "Ss", "Sf")
VARIABLES = CANONICAL_COEFFICIENTS + STORAGES
OBJECTIVE_METRICS = ("rmse", "nse", "kge")


def calibrate_emc_initial_center(
    priors,
    precipitation_mm: pd.Series,
    q_m3s: pd.Series,
    config: SACStaticCalibrationConfig,
    coefficient_bounds: dict[str, tuple[float, float]],
    *,
    area_km2: float,
) -> InitialCenterCalibration:
    objective_metric = _normalize_objective(config.objective)
    coefficient_names = priors.structure.hydrological_coefficient_names
    simulation_start, simulation_end = _optimization_period(config)
    objective_start = _objective_start(config, simulation_start, simulation_end)
    spinup_forcing_months = _spinup_forcing_months(config)
    if not config.enabled:
        return InitialCenterCalibration(
            values={},
            summary=_disabled_summary(
                priors,
                objective_metric,
                config,
                simulation_start,
                simulation_end,
                objective_start,
                spinup_forcing_months,
                coefficient_bounds,
            ),
            natural_hydrograph=pd.DataFrame(),
            grid_search=pd.DataFrame(),
            refinement=pd.DataFrame(),
        )

    simulation_mask = (precipitation_mm.index >= simulation_start) & (precipitation_mm.index <= simulation_end)
    precipitation = precipitation_mm.loc[simulation_mask].astype(float)
    q_obs = q_m3s.reindex(precipitation.index).astype(float)
    if precipitation.empty or q_obs.empty:
        raise ValueError("Initial center optimization period contains no data.")
    if q_obs.isna().any():
        raise ValueError("Observed discharge is missing within the initial center optimization period.")
    if len(precipitation) < spinup_forcing_months:
        raise ValueError(
            "Static-calibration period is shorter than the spin-up forcing block: "
            f"months={len(precipitation)}, spinup_forcing_months={spinup_forcing_months}."
        )

    seed_values = _initial_vector(priors, coefficient_names)
    x0 = seed_values[: len(coefficient_names)]
    fixed_storages = seed_values[len(coefficient_names) :]
    bounds = _search_bounds(coefficient_bounds, coefficient_names)
    lower = np.asarray([item[0] for item in bounds], dtype=float)
    upper = np.asarray([item[1] for item in bounds], dtype=float)
    q_obs_values = q_obs.to_numpy(dtype=float)
    score_start = int(precipitation.index.searchsorted(objective_start))
    if score_start >= len(precipitation) or precipitation.index[score_start] != objective_start:
        raise ValueError(
            "Static-calibration objective_start is not present in the monthly forcing timeline."
        )
    score_slice = slice(score_start, None)
    q_obs_scored = q_obs_values[score_slice]
    qsim_seed, seed_spinup_cycles, _ = _simulate_qsim(
        x0,
        fixed_storages,
        priors,
        precipitation,
        area_km2,
        config,
        coefficient_names,
    )
    before_rmse = _rmse(qsim_seed[score_slice], q_obs_scored)
    before_nse = _nse(qsim_seed[score_slice], q_obs_scored)
    before_kge = _kge(qsim_seed[score_slice], q_obs_scored)
    before_metric_loss = _objective_loss(objective_metric, before_rmse, before_nse, before_kge)
    before_loss = before_metric_loss if math.isfinite(before_metric_loss) else 1e6

    constraints = make_slsqp_constraints(
        coefficient_names,
        kl=float(priors.kl0),
        min_kf_minus_ks=priors.structure.constraints.min_kf_minus_ks,
    )

    def objective(x: np.ndarray) -> float:
        q_sim, _, _ = _simulate_qsim(
            x,
            fixed_storages,
            priors,
            precipitation,
            area_km2,
            config,
            coefficient_names,
        )
        rmse = _rmse(q_sim[score_slice], q_obs_scored)
        nse = _nse(q_sim[score_slice], q_obs_scored)
        kge = _kge(q_sim[score_slice], q_obs_scored)
        metric_loss = _objective_loss(objective_metric, rmse, nse, kge)
        if not math.isfinite(metric_loss):
            return 1e6
        return float(metric_loss)

    grid_search = _grid_search(
        priors=priors,
        precipitation=precipitation,
        q_obs_scored=q_obs_scored,
        score_slice=score_slice,
        area_km2=area_km2,
        objective_metric=objective_metric,
        x0=x0,
        lower=lower,
        upper=upper,
        config=config,
        fixed_storages=fixed_storages,
        coefficient_names=coefficient_names,
    )
    refinement, results = _refine_grid_candidates(
        grid_search=grid_search,
        objective=objective,
        bounds=bounds,
        constraints=constraints,
        priors=priors,
        precipitation=precipitation,
        q_obs_scored=q_obs_scored,
        score_slice=score_slice,
        area_km2=area_km2,
        objective_metric=objective_metric,
        lower=lower,
        upper=upper,
        config=config,
        fixed_storages=fixed_storages,
        coefficient_names=coefficient_names,
    )
    successful = refinement.loc[refinement["success"]].copy()
    if successful.empty:
        messages = "; ".join(refinement["message"].astype(str).unique())
        raise ValueError(f"Initial center optimization failed for every grid candidate: {messages}")
    selected_row = successful.sort_values(["loss", "start_rank"]).iloc[0]
    selected_result = results[int(selected_row["start_rank"])]
    refinement["selected"] = refinement["start_rank"] == int(selected_row["start_rank"])

    optimized_coefficients = np.asarray(selected_result.x, dtype=float)
    qsim_optimized, optimized_spinup_cycles, optimized_storages = _simulate_qsim(
        optimized_coefficients,
        fixed_storages,
        priors,
        precipitation,
        area_km2,
        config,
        coefficient_names,
    )
    after_rmse = _rmse(qsim_optimized[score_slice], q_obs_scored)
    after_nse = _nse(qsim_optimized[score_slice], q_obs_scored)
    after_kge = _kge(qsim_optimized[score_slice], q_obs_scored)
    after_loss = float(selected_result.fun)
    optimized = np.concatenate([optimized_coefficients, optimized_storages])
    values = {name: float(value) for name, value in zip(coefficient_names + STORAGES, optimized)}
    values.setdefault("kd", 0.0)
    values.setdefault("kmq", 0.0)
    validate_step_parameters(
        StepParameters(
            kp=values["kp"],
            ku=values["ku"],
            kr=values["kr"],
            kd=values["kd"],
            ks=values["ks"],
            kf=values["kf"],
            kmq=values["kmq"],
            kl=float(priors.kl0),
        ),
        min_kf_minus_ks=priors.structure.constraints.min_kf_minus_ks,
    )
    if any(values[name] < 0 for name in STORAGES):
        raise ValueError(f"Initial center optimization produced negative storage values: {values}.")

    return InitialCenterCalibration(
        values=values,
        summary=_summary_frame(
            enabled=True,
            success=bool(selected_result.success),
            message=str(selected_result.message),
            n_iter=int(selected_result.nit),
            objective_metric=objective_metric,
            before_rmse=before_rmse,
            after_rmse=after_rmse,
            before_nse=before_nse,
            after_nse=after_nse,
            before_kge=before_kge,
            after_kge=after_kge,
            before_loss=before_loss,
            after_loss=after_loss,
            seed_values=_reported_values(coefficient_names, seed_values),
            optimized_values=values,
            config=config,
            simulation_start=simulation_start,
            simulation_end=simulation_end,
            objective_start=objective_start,
            spinup_forcing_months=spinup_forcing_months,
            optimization_n_months=len(precipitation) - score_start,
            selected_grid_rank=int(selected_row["grid_rank"]),
            selected_start_rank=int(selected_row["start_rank"]),
            seed_spinup_cycles=seed_spinup_cycles,
            optimized_spinup_cycles=optimized_spinup_cycles,
            coefficient_names=coefficient_names,
            coefficient_bounds=coefficient_bounds,
        ),
        natural_hydrograph=_natural_hydrograph_frame(
            precipitation,
            q_obs,
            qsim_seed,
            qsim_optimized,
            score_start,
        ),
        grid_search=grid_search,
        refinement=refinement,
    )


def _optimization_period(config) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(config.period_start)
    end = pd.Timestamp(config.period_end)
    if start > end:
        raise ValueError(
            "static calibration period_start must be earlier than or equal to period_end. "
            f"Got {start.date()} > {end.date()}."
        )
    return start, end


def _objective_start(
    config,
    simulation_start: pd.Timestamp,
    simulation_end: pd.Timestamp,
) -> pd.Timestamp:
    objective_start = pd.Timestamp(config.objective_start)
    if not simulation_start <= objective_start <= simulation_end:
        raise ValueError(
            "static calibration objective_start must fall within period_start and period_end."
        )
    return objective_start


def _spinup_forcing_months(config) -> int:
    years = int(config.spinup_forcing_years)
    if years <= 0:
        raise ValueError("static calibration spinup_forcing_years must be positive.")
    return years * 12


def _initial_vector(priors, coefficient_names: tuple[str, ...]) -> np.ndarray:
    centers = {name: float(getattr(priors, f"{name}0")) for name in CANONICAL_COEFFICIENTS}
    return np.asarray(
        [
            *(centers[name] for name in coefficient_names),
            priors.su0,
            priors.ss0,
            priors.sf0,
        ],
        dtype=float,
    )


def _search_bounds(
    coefficient_bounds: dict[str, tuple[float, float]],
    coefficient_names: tuple[str, ...],
) -> list[tuple[float, float]]:
    bounds = [tuple(coefficient_bounds[name]) for name in coefficient_names]
    for name, value_range in zip(coefficient_names, bounds):
        lower, upper = [float(value) for value in value_range]
        if not 0.0 <= lower < upper <= 1.0:
            raise ValueError(
                f"coefficient_bounds.{name} must satisfy 0 <= lower < upper <= 1. "
                f"Got {value_range}."
            )
    return [(float(lower), float(upper)) for lower, upper in bounds]


def _grid_search(
    *,
    priors,
    precipitation: pd.Series,
    q_obs_scored: np.ndarray,
    score_slice: slice,
    area_km2: float,
    objective_metric: str,
    x0: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    config,
    fixed_storages: np.ndarray,
    coefficient_names: tuple[str, ...],
) -> pd.DataFrame:
    levels = int(config.grid_levels)
    grids = {}
    for index, name in enumerate(coefficient_names):
        grid_fn = _release_coefficient_grid if name in {"ku", "ks", "kf"} else np.linspace
        grids[name] = grid_fn(lower[index], upper[index], levels)
    mesh = np.meshgrid(*(grids[name] for name in coefficient_names), indexing="ij")
    grid_candidates = np.column_stack([values.reshape(-1) for values in mesh])
    if np.all((x0 >= lower) & (x0 <= upper)):
        candidates = np.vstack([x0[np.newaxis, :], grid_candidates])
        sources = np.concatenate([np.asarray(["initial_seed"]), np.full(len(grid_candidates), "grid")])
    else:
        candidates = grid_candidates
        sources = np.full(len(grid_candidates), "grid")
    feasible = coefficient_matrix_feasible_mask(
        candidates,
        coefficient_names,
        kl=float(priors.kl0),
        min_kf_minus_ks=priors.structure.constraints.min_kf_minus_ks,
    )
    candidates = candidates[feasible]
    sources = sources[feasible]

    frames = []
    batch_size = int(config.grid_batch_size)
    for start in range(0, len(candidates), batch_size):
        stop = min(start + batch_size, len(candidates))
        batch = candidates[start:stop]
        metrics = _evaluate_coefficient_batch(
            batch,
            fixed_storages,
            priors,
            precipitation,
            q_obs_scored,
            score_slice,
            area_km2,
            objective_metric,
            config,
            coefficient_names,
        )
        frame = pd.DataFrame(batch, columns=coefficient_names)
        frame.insert(0, "source", sources[start:stop])
        frame.insert(1, "objective", objective_metric)
        for name, values in metrics.items():
            frame[name] = values
        for name, value in zip(STORAGES, fixed_storages):
            frame[f"{name}_spinup_seed"] = float(value)
        frames.append(frame)
    if not frames:
        raise ValueError("Initial center grid search produced no feasible candidate.")
    result = pd.concat(frames, ignore_index=True)
    result = result.loc[np.isfinite(result["objective_loss"])].sort_values(
        ["objective_loss", "rmse", "source"],
        kind="stable",
    ).reset_index(drop=True)
    result.insert(0, "grid_rank", np.arange(1, len(result) + 1, dtype=int))
    result["selected_for_refinement"] = result["grid_rank"] <= min(
        int(config.grid_top_k),
        len(result),
    )
    return result


def _release_coefficient_grid(lower: float, upper: float, levels: int) -> np.ndarray:
    """Space release coefficients approximately evenly in residence time."""
    eps = 1e-8
    clipped = np.clip([lower, upper], eps, 1.0 - eps)
    residence = -1.0 / np.log1p(-clipped)
    values = 1.0 - np.exp(-1.0 / np.geomspace(residence[0], residence[1], levels))
    values = np.sort(values)
    values[0] = float(lower)
    values[-1] = float(upper)
    return values


def _evaluate_coefficient_batch(
    coefficients: np.ndarray,
    fixed_storages: np.ndarray,
    priors,
    precipitation: pd.Series,
    q_obs_scored: np.ndarray,
    score_slice: slice,
    area_km2: float,
    objective_metric: str,
    config,
    coefficient_names: tuple[str, ...],
) -> dict[str, np.ndarray]:
    upper, slow, fast, spinup_cycles = _spinup_batch(
        coefficients,
        fixed_storages,
        priors,
        precipitation.iloc[: _spinup_forcing_months(config)].to_numpy(dtype=float),
        config,
        coefficient_names,
    )
    count = len(q_obs_scored)
    sum_sim = np.zeros(len(coefficients), dtype=float)
    sum_sim_sq = np.zeros(len(coefficients), dtype=float)
    sum_cross = np.zeros(len(coefficients), dtype=float)
    sum_sq_error = np.zeros(len(coefficients), dtype=float)
    score_start = int(score_slice.start or 0)
    score_position = 0
    for step, (date, precipitation_mm) in enumerate(precipitation.items()):
        upper, slow, fast, qsim_mm = _advance_batch(
            float(precipitation_mm),
            upper,
            slow,
            fast,
            coefficients,
            coefficient_names,
            structure=priors.structure,
            net_loss_coefficient=float(priors.kl0),
        )
        if step < score_start:
            continue
        q_sim = np.asarray(
            mm_month_to_m3s(qsim_mm, area_km2, float(date.days_in_month)),
            dtype=float,
        )
        observed = float(q_obs_scored[score_position])
        sum_sim += q_sim
        sum_sim_sq += q_sim**2
        sum_cross += q_sim * observed
        sum_sq_error += (q_sim - observed) ** 2
        score_position += 1

    obs_mean = float(np.mean(q_obs_scored))
    obs_std = float(np.std(q_obs_scored, ddof=0))
    obs_variance_sum = float(np.sum((q_obs_scored - obs_mean) ** 2))
    sim_mean = sum_sim / count
    sim_variance = np.maximum(sum_sim_sq / count - sim_mean**2, 0.0)
    sim_std = np.sqrt(sim_variance)
    covariance = sum_cross / count - sim_mean * obs_mean
    r = np.divide(
        covariance,
        sim_std * obs_std,
        out=np.full_like(covariance, np.nan),
        where=sim_std > 0.0,
    )
    alpha = sim_std / obs_std
    beta = sim_mean / obs_mean
    rmse = np.sqrt(sum_sq_error / count)
    nse = 1.0 - sum_sq_error / obs_variance_sum
    kge = 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
    if objective_metric == "rmse":
        objective_loss = rmse
    elif objective_metric == "nse":
        objective_loss = 1.0 - nse
    elif objective_metric == "kge":
        objective_loss = 1.0 - kge
    else:
        raise ValueError(f"Unsupported initial center objective: {objective_metric!r}.")
    return {
        "objective_loss": objective_loss,
        "rmse": rmse,
        "nse": nse,
        "kge": kge,
        "spinup_cycles": spinup_cycles,
    }


def _spinup_batch(
    coefficients: np.ndarray,
    fixed_storages: np.ndarray,
    priors,
    forcing: np.ndarray,
    config,
    coefficient_names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_candidates = len(coefficients)
    upper = np.full(n_candidates, float(fixed_storages[0]), dtype=float)
    slow = np.full(n_candidates, float(fixed_storages[1]), dtype=float)
    fast = np.full(n_candidates, float(fixed_storages[2]), dtype=float)
    cycles_to_convergence = np.zeros(n_candidates, dtype=int)
    if len(forcing) == 0:
        return upper, slow, fast, cycles_to_convergence

    tolerance = float(config.spinup_tolerance)
    max_cycles = int(config.spinup_max_cycles)
    converged = np.zeros(n_candidates, dtype=bool)
    for cycle in range(1, max_cycles + 1):
        upper_before = upper.copy()
        slow_before = slow.copy()
        fast_before = fast.copy()
        for precipitation_mm in forcing:
            upper, slow, fast, _ = _advance_batch(
                float(precipitation_mm),
                upper,
                slow,
                fast,
                coefficients,
                coefficient_names,
                structure=priors.structure,
                net_loss_coefficient=float(priors.kl0),
            )
        relative_change = np.maximum.reduce(
            [
                np.abs(upper - upper_before) / np.maximum.reduce([np.abs(upper), np.abs(upper_before), np.ones(n_candidates)]),
                np.abs(slow - slow_before)
                / np.maximum.reduce([np.abs(slow), np.abs(slow_before), np.ones_like(slow)]),
                np.abs(fast - fast_before) / np.maximum.reduce([np.abs(fast), np.abs(fast_before), np.ones(n_candidates)]),
            ]
        )
        newly_converged = (~converged) & (relative_change <= tolerance)
        cycles_to_convergence[newly_converged] = cycle
        converged |= newly_converged
        if converged.all():
            break
    if not converged.all():
        cycles_to_convergence[~converged] = max_cycles
    return upper, slow, fast, cycles_to_convergence


def _advance_batch(
    precipitation_mm: float,
    upper: np.ndarray,
    slow: np.ndarray,
    fast: np.ndarray,
    coefficients: np.ndarray,
    coefficient_names: tuple[str, ...],
    *,
    structure: EMCStructureConfig,
    net_loss_coefficient: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    active = np.zeros(
        (len(coefficients), len(structure.coefficient_names)),
        dtype=float,
    )
    active_indices = {
        name: index for index, name in enumerate(structure.coefficient_names)
    }
    for source_index, name in enumerate(coefficient_names):
        active[:, active_indices[name]] = coefficients[:, source_index]
    if "kl" in active_indices:
        active[:, active_indices["kl"]] = net_loss_coefficient
    tank = emc_tank_step(
        np.full(len(coefficients), precipitation_mm, dtype=float),
        upper,
        slow,
        fast,
        structure.expand_coefficients(active),
        upper_tank_update_order=structure.upper_tank_update_order,
    )
    return (
        tank.upper_next,
        tank.slow_next,
        tank.conduit_next,
        tank.qsim_mm,
    )


def _refine_grid_candidates(
    *,
    grid_search: pd.DataFrame,
    objective,
    bounds: list[tuple[float, float]],
    constraints: list[dict],
    priors,
    precipitation: pd.Series,
    q_obs_scored: np.ndarray,
    score_slice: slice,
    area_km2: float,
    objective_metric: str,
    lower: np.ndarray,
    upper: np.ndarray,
    config,
    fixed_storages: np.ndarray,
    coefficient_names: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[int, object]]:
    starts = grid_search.loc[grid_search["selected_for_refinement"]]
    rows: list[dict[str, float | int | bool | str]] = []
    results: dict[int, object] = {}
    for start_rank, (_, candidate) in enumerate(starts.iterrows(), start=1):
        start = candidate.loc[list(coefficient_names)].to_numpy(dtype=float)
        result = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={
                "maxiter": int(config.maxiter),
                "ftol": 1e-9,
                "disp": False,
            },
        )
        results[start_rank] = result
        values = np.asarray(result.x, dtype=float)
        q_sim, spinup_cycles, equilibrium_storages = _simulate_qsim(
            values,
            fixed_storages,
            priors,
            precipitation,
            area_km2,
            config,
            coefficient_names,
        )
        rmse = _rmse(q_sim[score_slice], q_obs_scored)
        nse = _nse(q_sim[score_slice], q_obs_scored)
        kge = _kge(q_sim[score_slice], q_obs_scored)
        rows.append(
            {
                "start_rank": start_rank,
                "grid_rank": int(candidate["grid_rank"]),
                "success": bool(result.success and math.isfinite(float(result.fun))),
                "message": str(result.message),
                "n_iter": int(result.nit),
                "objective": objective_metric,
                "metric_loss": _objective_loss(objective_metric, rmse, nse, kge),
                "loss": float(result.fun),
                "rmse": rmse,
                "nse": nse,
                "kge": kge,
                "spinup_cycles": spinup_cycles,
                "at_lower_bounds": ",".join(
                    name for name, value, bound in zip(coefficient_names, values, lower) if abs(value - bound) <= 1e-6
                ),
                "at_upper_bounds": ",".join(
                    name for name, value, bound in zip(coefficient_names, values, upper) if abs(value - bound) <= 1e-6
                ),
                **{name: float(value) for name, value in zip(coefficient_names, values)},
                **{
                    name: float(value)
                    for name, value in zip(STORAGES, equilibrium_storages)
                },
            }
        )
    return pd.DataFrame(rows), results


def _normalize_objective(objective: str) -> str:
    normalized = str(objective).strip().lower().replace("-", "_")
    aliases = {
        "natural_rmse": "rmse",
        "natural_nse": "nse",
        "negative_nse": "nse",
        "_nse": "nse",
        "natural_kge": "kge",
        "negative_kge": "kge",
        "_kge": "kge",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in OBJECTIVE_METRICS:
        allowed = ", ".join(OBJECTIVE_METRICS)
        raise ValueError(f"static_calibration.objective must be one of: {allowed}. Got {objective!r}.")
    return normalized


def _objective_loss(objective_metric: str, rmse: float, nse: float, kge: float) -> float:
    if objective_metric == "rmse":
        return float(rmse)
    if objective_metric == "nse":
        return float(1.0 - nse)
    if objective_metric == "kge":
        return float(1.0 - kge)
    raise ValueError(f"Unsupported initial center objective: {objective_metric!r}.")


def _simulate_qsim(
    coefficients: np.ndarray,
    fixed_storages: np.ndarray,
    priors,
    precipitation_mm: pd.Series,
    area_km2: float,
    config,
    coefficient_names: tuple[str, ...],
) -> tuple[np.ndarray, int, np.ndarray]:
    columns = {name: float(value) for name, value in zip(coefficient_names, coefficients)}
    kp, ku, kr, ks, kf = (columns[name] for name in ("kp", "ku", "kr", "ks", "kf"))
    kd = columns.get("kd", 0.0)
    kmq = columns.get("kmq", 0.0)
    su, ss, sf = [float(value) for value in fixed_storages]
    try:
        validate_step_parameters(
            StepParameters(
                kp=kp,
                ku=ku,
                kr=kr,
                kd=kd,
                ks=ks,
                kf=kf,
                kmq=kmq,
                kl=float(priors.kl0),
            ),
            min_kf_minus_ks=priors.structure.constraints.min_kf_minus_ks,
        )
    except ValueError:
        return (
            np.full(len(precipitation_mm), np.nan, dtype=float),
            0,
            np.full(len(STORAGES), np.nan, dtype=float),
        )
    if su < 0 or ss < 0 or sf < 0:
        return (
            np.full(len(precipitation_mm), np.nan, dtype=float),
            0,
            np.full(len(STORAGES), np.nan, dtype=float),
        )

    coefficient_batch = np.asarray(coefficients, dtype=float)[np.newaxis, :]
    upper, slow, fast, spinup_cycles = _spinup_batch(
        coefficient_batch,
        fixed_storages,
        priors,
        precipitation_mm.iloc[: _spinup_forcing_months(config)].to_numpy(dtype=float),
        config,
        coefficient_names,
    )
    equilibrium_storages = np.asarray(
        [upper[0], slow[0], fast[0]],
        dtype=float,
    )
    q_sim = []
    for date, precipitation in precipitation_mm.items():
        upper, slow, fast, qsim_mm = _advance_batch(
            float(precipitation),
            upper,
            slow,
            fast,
            coefficient_batch,
            coefficient_names,
            structure=priors.structure,
            net_loss_coefficient=float(priors.kl0),
        )
        q_sim.append(float(mm_month_to_m3s(qsim_mm[0], area_km2, float(date.days_in_month))))

    return np.asarray(q_sim, dtype=float), int(spinup_cycles[0]), equilibrium_storages


def _natural_hydrograph_frame(
    precipitation_mm: pd.Series,
    q_obs_m3s: pd.Series,
    qsim_seed_m3s: np.ndarray,
    qsim_optimized_m3s: np.ndarray,
    objective_start_index: int,
) -> pd.DataFrame:
    qobs = q_obs_m3s.to_numpy(dtype=float)
    used_in_objective = np.arange(len(precipitation_mm)) >= objective_start_index
    return pd.DataFrame(
        {
            "date": precipitation_mm.index,
            "phase": np.where(used_in_objective, "objective", "excluded_from_objective"),
            "used_in_objective": used_in_objective,
            "precipitation_mm": precipitation_mm.to_numpy(dtype=float),
            "Qobs_m3s": qobs,
            "Qsim_seed_m3s": qsim_seed_m3s,
            "Qsim_optimized_m3s": qsim_optimized_m3s,
            "error_seed_m3s": qsim_seed_m3s - qobs,
            "error_optimized_m3s": qsim_optimized_m3s - qobs,
        }
    )


def _kge(simulated: np.ndarray, observed: np.ndarray) -> float:
    mask = np.isfinite(simulated) & np.isfinite(observed)
    simulated = simulated[mask]
    observed = observed[mask]
    if len(simulated) < 2:
        return np.nan

    obs_std = float(np.std(observed, ddof=0))
    sim_std = float(np.std(simulated, ddof=0))
    obs_mean = float(np.mean(observed))
    sim_mean = float(np.mean(simulated))
    if obs_std == 0 or obs_mean == 0:
        return np.nan
    r = float(np.corrcoef(observed, simulated)[0, 1]) if sim_std > 0 else np.nan
    alpha = sim_std / obs_std
    beta = sim_mean / obs_mean
    if not np.isfinite([r, alpha, beta]).all():
        return np.nan
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def _nse(simulated: np.ndarray, observed: np.ndarray) -> float:
    mask = np.isfinite(simulated) & np.isfinite(observed)
    simulated = simulated[mask]
    observed = observed[mask]
    if len(simulated) == 0:
        return np.nan
    denominator = float(np.sum((observed - np.mean(observed)) ** 2))
    if denominator == 0:
        return np.nan
    numerator = float(np.sum((simulated - observed) ** 2))
    return float(1.0 - numerator / denominator)


def _rmse(simulated: np.ndarray, observed: np.ndarray) -> float:
    mask = np.isfinite(simulated) & np.isfinite(observed)
    simulated = simulated[mask]
    observed = observed[mask]
    if len(simulated) == 0:
        return np.nan
    return float(np.sqrt(np.mean((simulated - observed) ** 2)))


def _disabled_summary(
    priors,
    objective_metric: str,
    config,
    simulation_start: pd.Timestamp,
    simulation_end: pd.Timestamp,
    objective_start: pd.Timestamp,
    spinup_forcing_months: int,
    coefficient_bounds: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    coefficient_names = priors.structure.hydrological_coefficient_names
    values = _reported_values(coefficient_names, _initial_vector(priors, coefficient_names))
    return _summary_frame(
        enabled=False,
        success=True,
        message="disabled",
        n_iter=0,
        objective_metric=objective_metric,
        before_rmse=np.nan,
        after_rmse=np.nan,
        before_nse=np.nan,
        after_nse=np.nan,
        before_kge=np.nan,
        after_kge=np.nan,
        before_loss=np.nan,
        after_loss=np.nan,
        seed_values=values,
        optimized_values=values,
        config=config,
        simulation_start=simulation_start,
        simulation_end=simulation_end,
        objective_start=objective_start,
        spinup_forcing_months=spinup_forcing_months,
        optimization_n_months=0,
        selected_grid_rank=0,
        selected_start_rank=0,
        seed_spinup_cycles=0,
        optimized_spinup_cycles=0,
        coefficient_names=coefficient_names,
        coefficient_bounds=coefficient_bounds,
    )


def _summary_frame(
    *,
    enabled: bool,
    success: bool,
    message: str,
    n_iter: int,
    objective_metric: str,
    before_rmse: float,
    after_rmse: float,
    before_nse: float,
    after_nse: float,
    before_kge: float,
    after_kge: float,
    before_loss: float,
    after_loss: float,
    seed_values: dict[str, float],
    optimized_values: dict[str, float],
    config,
    simulation_start: pd.Timestamp | None,
    simulation_end: pd.Timestamp | None,
    objective_start: pd.Timestamp | None,
    spinup_forcing_months: int,
    optimization_n_months: int,
    selected_grid_rank: int,
    selected_start_rank: int,
    seed_spinup_cycles: int,
    optimized_spinup_cycles: int,
    coefficient_names: tuple[str, ...],
    coefficient_bounds: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    rows = [
        ("enabled", "", bool(enabled), bool(enabled), ""),
        ("success", "", bool(success), bool(success), ""),
        ("objective", "Metric optimized for initial-center calibration.", objective_metric, objective_metric, ""),
        ("message", "", message, message, ""),
        ("n_iter", "", int(n_iter), int(n_iter), "count"),
        (
            "simulation_period_start",
            "First month simulated, including tank warm-up.",
            "" if simulation_start is None else str(simulation_start.date()),
            "" if simulation_start is None else str(simulation_start.date()),
            "",
        ),
        (
            "simulation_period_end",
            "Last natural-period month simulated and scored.",
            "" if simulation_end is None else str(simulation_end.date()),
            "" if simulation_end is None else str(simulation_end.date()),
            "",
        ),
        (
            "spinup_forcing_years",
            "Years in the forcing block repeated to obtain cyclic-equilibrium tank states.",
            int(spinup_forcing_months // 12),
            int(spinup_forcing_months // 12),
            "count",
        ),
        (
            "spinup_forcing_months",
            "Months in the forcing block repeated to obtain cyclic-equilibrium tank states.",
            int(spinup_forcing_months),
            int(spinup_forcing_months),
            "count",
        ),
        (
            "spinup_cycles",
            "Repeated warm-up-forcing cycles required for state convergence.",
            int(seed_spinup_cycles),
            int(optimized_spinup_cycles),
            "count",
        ),
        (
            "states_searched",
            "Tank states are excluded from grid search and SLSQP; optimized values are cyclic spin-up equilibria.",
            False,
            False,
            "",
        ),
        (
            "optimization_period_start",
            "First month included in objective metrics; independent of the spin-up forcing block.",
            "" if objective_start is None else str(objective_start.date()),
            "" if objective_start is None else str(objective_start.date()),
            "",
        ),
        (
            "optimization_period_end",
            "Last month included in objective metrics.",
            "" if simulation_end is None else str(simulation_end.date()),
            "" if simulation_end is None else str(simulation_end.date()),
            "",
        ),
        (
            "optimization_n_months",
            "Number of monthly records from objective_start through period_end.",
            int(optimization_n_months),
            int(optimization_n_months),
            "count",
        ),
        ("natural_rmse", "RMSE over the initial-center optimization window.", before_rmse, after_rmse, "m3/s"),
        ("natural_nse", "NSE over the initial-center optimization window.", before_nse, after_nse, ""),
        ("natural_kge", "KGE over the initial-center optimization window.", before_kge, after_kge, ""),
        (
            "loss",
            "Optimizer minimization loss for the selected objective metric.",
            before_loss,
            after_loss,
            "",
        ),
        ("calibration_kl", "Anthropogenic coefficient fixed during natural-period calibration.", 0.0, 0.0, ""),
        (
            "grid_levels",
            "Number of coarse-grid values per hydrological coefficient.",
            np.nan if config is None else int(config.grid_levels),
            np.nan if config is None else int(config.grid_levels),
            "count",
        ),
        (
            "grid_top_k",
            "Number of coarse-grid candidates refined by SLSQP.",
            np.nan if config is None else int(config.grid_top_k),
            np.nan if config is None else int(config.grid_top_k),
            "count",
        ),
        (
            "grid_batch_size",
            "Maximum coefficient combinations evaluated in one vectorized batch.",
            np.nan if config is None else int(config.grid_batch_size),
            np.nan if config is None else int(config.grid_batch_size),
            "count",
        ),
        ("selected_grid_rank", "Coarse-grid rank of the selected refinement start.", selected_grid_rank, selected_grid_rank, "count"),
        ("selected_start_rank", "Multi-start SLSQP rank selected by final loss.", selected_start_rank, selected_start_rank, "count"),
        (
            "maxiter",
            "Maximum SLSQP iterations configured for initial-center optimization.",
            np.nan if config is None else int(config.maxiter),
            np.nan if config is None else int(config.maxiter),
            "count",
        ),
    ]
    if config is not None:
        for name, (lower, upper) in zip(
            coefficient_names,
            _search_bounds(coefficient_bounds, coefficient_names),
        ):
            rows.append(
                (
                    f"{name}_search_bounds",
                    "Broad bounds used by coarse search and SLSQP refinement.",
                    f"{lower},{upper}",
                    f"{lower},{upper}",
                    "",
                )
            )
    for name in VARIABLES:
        description = (
            "Configured spin-up seed; optimized value is the selected coefficients' cyclic equilibrium state."
            if name in STORAGES
            else "Disabled by model structure; fixed at zero."
            if name in {"kd", "kmq"} and name not in coefficient_names
            else "Configured midpoint used as the grid seed."
        )
        rows.append(
            (
                name,
                description,
                seed_values[name],
                optimized_values[name],
                "mm" if name in STORAGES else "",
            )
        )
    return pd.DataFrame(rows, columns=["item", "description", "seed_value", "optimized_value", "unit"])


def _reported_values(
    coefficient_names: tuple[str, ...],
    vector: np.ndarray,
) -> dict[str, float]:
    values = {
        name: float(value)
        for name, value in zip(coefficient_names + STORAGES, vector)
    }
    values.setdefault("kd", 0.0)
    values.setdefault("kmq", 0.0)
    return values
