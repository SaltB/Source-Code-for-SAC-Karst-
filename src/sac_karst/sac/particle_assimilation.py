from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from sac_karst.epikarst_matrix_conduit.dynamics import emc_tank_step
from sac_karst.epikarst_matrix_conduit.structure import EMCStructureConfig
from sac_karst.epikarst_matrix_conduit.units import mm_month_to_m3s
from sac_karst.sac.environment import SACEnvironment, SACEnvironmentState
from sac_karst.sac.particle_filter import (
    LinearAutoregressiveForecaster,
    ParticleFilterConfig,
    effective_sample_size,
    fit_linear_autoregressive_forecaster,
    mix_particle_forecast_with_reference,
    mixed_forecast_reference,
    updated_observation_weights,
    systematic_resample,
    translate_particle_quantiles_to_mixed_forecast,
    weighted_quantile,
)


@dataclass
class ParticleEnsemble:
    """Continuous posterior particle ensemble carried between evaluation splits."""

    upper: np.ndarray
    slow: np.ndarray
    fast: np.ndarray
    coefficient_history: np.ndarray
    weights: np.ndarray
    numpy_rng_state: dict | None = None
    torch_rng_state: torch.Tensor | None = None
    cuda_rng_state: torch.Tensor | None = None


def run_particle_filter(
    trainer,
    environment: SACEnvironment,
    *,
    config: ParticleFilterConfig,
    initial_state: SACEnvironmentState | None = None,
    ensemble: ParticleEnsemble | None = None,
    linear_ar_forecaster: LinearAutoregressiveForecaster | None = None,
) -> tuple[pd.DataFrame, ParticleEnsemble]:
    """Run causally scored EMC particle filtering over one continuous split.

    The reported ``Qsim_m3s`` is reconstructed with the prior particle weights.
    The returned ensemble has already assimilated each month's observation and is
    therefore the only valid starting point for the following split.
    """

    if not isinstance(environment.structure, EMCStructureConfig):
        raise ValueError("Particle-filter evaluation currently supports only model.type='emc'.")
    if initial_state is not None and ensemble is not None:
        raise ValueError("Provide either initial_state or ensemble, not both.")
    if ensemble is None:
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)
        rng = np.random.default_rng(config.seed)
        ensemble = _initialize_ensemble(environment, config.n_particles, initial_state)
    elif len(ensemble.weights) != config.n_particles:
        raise ValueError("Particle ensemble size does not match evaluation.particle_filter.n_particles.")
    else:
        rng = np.random.default_rng()
        if ensemble.numpy_rng_state is not None:
            rng.bit_generator.state = ensemble.numpy_rng_state
        if ensemble.torch_rng_state is not None:
            torch.set_rng_state(ensemble.torch_rng_state)
        if torch.cuda.is_available() and ensemble.cuda_rng_state is not None:
            torch.cuda.set_rng_state(ensemble.cuda_rng_state)

    dataset = environment.dataset
    if config.mixed_forecast_reference == "linear_ar" and linear_ar_forecaster is None:
        linear_ar_forecaster = fit_linear_autoregressive_forecaster(
            dataset.q_target_m3s.to_numpy(dtype=float),
            environment.active_indices,
            config.mixed_forecast_linear_ar_lags,
        )
    names = environment.tank_model.spec.parameter_names
    n_regions = dataset.n_subregions
    n_parameters = len(names)
    initial = np.asarray(
        [getattr(environment.parameterization, f"{name}0") for name in names], dtype=float
    )
    initial_reference = np.broadcast_to(initial, (config.n_particles, n_regions, n_parameters))
    lower = np.asarray([environment.parameterization.bounds[name].lower for name in names])
    upper_bounds = np.asarray([environment.parameterization.bounds[name].upper for name in names])
    base_rate = np.asarray([environment.config.same_month_update_rate[name] for name in names])
    max_rate = (
        base_rate
        if environment.config.same_month_max_update_rate is None
        else np.asarray([environment.config.same_month_max_update_rate[name] for name in names])
    )
    history_capacity = (
        12
        if environment.config.same_month_reference_mode == "previous_year"
        else 12 * environment.config.same_month_reference_window_years
    )
    active_indices = environment.active_indices
    observations = _batch_observations(
        environment, int(active_indices[0]), ensemble, initial_reference
    )
    records: list[dict[str, float | pd.Timestamp]] = []
    for position, raw_step_index in enumerate(active_indices):
        step_index = int(raw_step_index)
        prior_upper = ensemble.upper
        prior_slow = ensemble.slow
        prior_fast = ensemble.fast
        actions = _sample_actions(trainer, observations)
        regional_actions = actions[:, : n_regions * n_parameters].reshape(
            config.n_particles, n_regions, n_parameters
        )
        coefficients, ensemble.coefficient_history = _apply_actions(
            regional_actions,
            ensemble.coefficient_history,
            initial_reference,
            lower,
            upper_bounds,
            base_rate,
            max_rate,
            environment,
            step_index,
            history_capacity,
        )
        tank = emc_tank_step(
            dataset.precipitation_at(step_index),
            prior_upper,
            prior_slow,
            prior_fast,
            environment.structure.expand_coefficients(coefficients),
            upper_tank_update_order=environment.structure.upper_tank_update_order,
        )
        ensemble.upper = np.maximum(tank.upper_next, 0.0)
        ensemble.slow = np.maximum(tank.slow_next, 0.0)
        ensemble.fast = np.maximum(tank.conduit_next, 0.0)
        next_upper, next_slow, next_fast = ensemble.upper, ensemble.slow, ensemble.fast
        days = float(dataset.dates[step_index].days_in_month)
        simulated = np.sum(
            mm_month_to_m3s(tank.qsim_mm, dataset.areas_km2, days), axis=1
        )
        observed = dataset.q_target_at(step_index)
        prior_weights = ensemble.weights
        posterior = updated_observation_weights(
            prior_weights,
            simulated,
            observed,
            _observation_scale(config, environment),
            weight_update_mode=config.weight_update_mode,
            likelihood=config.observation_likelihood,
            student_t_degrees_of_freedom=config.student_t_degrees_of_freedom,
        )
        reconstructed_upper = np.average(prior_upper, axis=0, weights=prior_weights)
        reconstructed_slow = np.average(prior_slow, axis=0, weights=prior_weights)
        reconstructed_fast = np.average(prior_fast, axis=0, weights=prior_weights)
        reconstructed_coefficients = np.average(coefficients, axis=0, weights=prior_weights)
        reconstructed = emc_tank_step(
            dataset.precipitation_at(step_index),
            reconstructed_upper,
            reconstructed_slow,
            reconstructed_fast,
            environment.structure.expand_coefficients(reconstructed_coefficients),
            upper_tank_update_order=environment.structure.upper_tank_update_order,
        )
        particle_qsim = float(np.sum(mm_month_to_m3s(reconstructed.qsim_mm, dataset.areas_km2, days)))
        reference_qsim = mixed_forecast_reference(
            config,
            dataset.q_target_m3s.to_numpy(dtype=float),
            step_index,
            linear_ar_forecaster,
        )
        qsim = float(
            mix_particle_forecast_with_reference(
                particle_qsim,
                reference_qsim,
                config.particle_forecast_weight,
            )
        )
        state_reconstruction_weights = prior_weights
        if (
            config.particle_forecast_weight < 1.0
            and config.mixed_state_reconstruction == "pseudo_observation"
        ):
            state_reconstruction_weights = updated_observation_weights(
                prior_weights,
                simulated,
                qsim,
                _observation_scale(config, environment),
                weight_update_mode=config.weight_update_mode,
                likelihood=config.observation_likelihood,
                student_t_degrees_of_freedom=config.student_t_degrees_of_freedom,
            )
        ess = effective_sample_size(posterior)
        done = position + 1 == len(active_indices)
        if not done:
            next_ensemble = ParticleEnsemble(
                ensemble.upper, ensemble.slow, ensemble.fast, ensemble.coefficient_history, posterior
            )
            next_observations = _batch_observations(
                environment, int(active_indices[position + 1]), next_ensemble, initial_reference
            )
        if ess < config.resample_ess_ratio * config.n_particles:
            indices = systematic_resample(posterior, rng)
            ensemble = ParticleEnsemble(
                ensemble.upper[indices].copy(),
                ensemble.slow[indices].copy(),
                ensemble.fast[indices].copy(),
                ensemble.coefficient_history[indices].copy(),
                np.full(config.n_particles, 1.0 / config.n_particles),
            )
            if not done:
                observations = next_observations[indices].copy()
            resampled = True
        else:
            ensemble.weights = posterior
            if not done:
                observations = next_observations
            resampled = False
        records.append(
            _record(
                environment, step_index, qsim, particle_qsim, simulated, prior_weights, posterior,
                state_reconstruction_weights,
                ess, resampled,
                next_upper, next_slow, next_fast, ensemble, coefficients, names, config.forecast_quantiles,
                reference_qsim,
            )
        )
    ensemble.numpy_rng_state = rng.bit_generator.state
    ensemble.torch_rng_state = torch.get_rng_state()
    ensemble.cuda_rng_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    return pd.DataFrame(records), ensemble


def _initialize_ensemble(
    environment: SACEnvironment, n_particles: int, state: SACEnvironmentState | None,
) -> ParticleEnsemble:
    n_regions = environment.dataset.n_subregions
    n_parameters = len(environment.tank_model.spec.parameter_names)
    if state is None:
        tank_state = environment.tank_model.create_state(
            n_regions, environment.parameterization.initial_storages_mm
        )
        history = np.empty((0, n_regions, n_parameters), dtype=float)
    else:
        tank_state = state.tank_state
        history = np.asarray(state.coefficient_history, dtype=float)
    features = environment.tank_model.state_features(tank_state)
    return ParticleEnsemble(
        upper=np.broadcast_to(features["Su"], (n_particles, n_regions)).astype(float, copy=True),
        slow=np.broadcast_to(features["Ss"], (n_particles, n_regions)).astype(float, copy=True),
        fast=np.broadcast_to(features["Sf"], (n_particles, n_regions)).astype(float, copy=True),
        coefficient_history=np.broadcast_to(history, (n_particles, *history.shape)).astype(float, copy=True),
        weights=np.full(n_particles, 1.0 / n_particles),
    )


def _apply_actions(
    actions,
    history,
    initial,
    lower,
    upper,
    base_rate,
    max_rate,
    environment,
    step_index,
    capacity,
):
    scaled = np.clip(actions, -1.0, 1.0)
    target = np.where(
        scaled < 0.0,
        initial + scaled * (initial - lower.reshape(1, 1, -1)),
        initial + scaled * (upper.reshape(1, 1, -1) - initial),
    )
    target = np.clip(target, lower.reshape(1, 1, -1), upper.reshape(1, 1, -1))
    target = environment.tank_model.constrain_parameters(target, environment.config.eps)
    if history.shape[1] >= 12:
        reference = (
            history[:, -12]
            if environment.config.same_month_reference_mode == "previous_year"
            else np.mean(history[:, -12::-12], axis=1)
        )
        anomaly = environment.precipitation_same_month_anomaly[step_index].reshape(1, -1, 1)
        rate = base_rate.reshape(1, 1, -1) + anomaly * (max_rate - base_rate).reshape(1, 1, -1)
        coefficients = (1.0 - rate) * reference + rate * target
    else:
        coefficients = target
    coefficients = environment.tank_model.constrain_parameters(coefficients, environment.config.eps)
    history = np.concatenate([history, coefficients[:, None]], axis=1)[:, -capacity:]
    return coefficients, history


def _batch_observations(environment, step_index, ensemble, initial_reference):
    dataset = environment.dataset
    layout = dataset._feature_layout
    n_particles = len(ensemble.weights)
    base = dataset._base_feature_tensor[step_index]
    values = np.broadcast_to(base, (n_particles, *base.shape)).copy()
    values[:, :, layout.storage] = np.stack([ensemble.upper, ensemble.slow, ensemble.fast], axis=2).astype(np.float32)
    history = ensemble.coefficient_history
    if history.shape[1] < 12:
        reference = initial_reference
    elif environment.config.same_month_reference_mode == "previous_year":
        reference = history[:, -12]
    else:
        reference = np.mean(history[:, -12::-12], axis=1)
    values[:, :, layout.coefficients] = reference.astype(np.float32)
    result = values.reshape(n_particles, -1).astype(np.float32, copy=False)
    tail = np.concatenate([
        dataset.discharge_history_values(step_index, environment.config.discharge_history_lags),
        dataset.precipitation_history_values(step_index, environment.config.precipitation_history_lags),
    ]).astype(np.float32, copy=False)
    if tail.size:
        result = np.concatenate([result, np.broadcast_to(tail, (n_particles, len(tail)))], axis=1)
    return environment.normalizer.transform(result) if environment.normalizer is not None else result


def _sample_actions(trainer, observations):
    tensor = torch.as_tensor(observations, dtype=torch.float32, device=trainer.agent.device)
    with torch.no_grad():
        return trainer.agent.actor.sample(tensor)[0].cpu().numpy()


def _observation_scale(config: ParticleFilterConfig, environment: SACEnvironment) -> float:
    if config.observation_error_scale_m3s is None:
        return max(float(environment.q_std), config.minimum_observation_error_scale_m3s)
    return float(config.observation_error_scale_m3s)


def _record(
    environment,
    step_index,
    qsim,
    particle_qsim,
    simulated,
    prior,
    posterior,
    state_reconstruction_weights,
    ess,
    resampled,
    upper,
    slow,
    fast,
    ensemble,
    coefficients,
    names,
    quantiles,
    reference_qsim,
):
    dataset = environment.dataset
    qtarget = dataset.q_target_at(step_index)
    qactual = dataset.q_actual_at(step_index)
    record: dict[str, float | pd.Timestamp] = {
        "date": pd.Timestamp(dataset.dates[step_index]), "Qsim_m3s": qsim,
        "Qparticle_m3s": particle_qsim,
        "Qmixed_reference_m3s": np.nan if reference_qsim is None else float(reference_qsim),
        "Qobs_m3s": qtarget, "Qtarget_m3s": qtarget, "Qactual_m3s": qactual,
        "Qensemble_mean_m3s": float(np.average(simulated, weights=prior)),
        "Qensemble_std_m3s": float(np.sqrt(np.average((simulated - np.average(simulated, weights=prior)) ** 2, weights=prior))),
        "posterior_ess": float(ess), "resampled": float(resampled),
        "n_slow_tanks": 1.0,
    }
    particle_quantiles = weighted_quantile(simulated, prior, quantiles)
    mixed_quantiles = translate_particle_quantiles_to_mixed_forecast(
        particle_quantiles,
        particle_qsim,
        qsim,
    )
    for q, value in zip(quantiles, mixed_quantiles, strict=True):
        record[f"Qsim_q{int(round(100 * q)):02d}_m3s"] = float(value)
    for name, values in (("Su", upper), ("Ss", slow), ("Sf", fast)):
        posterior_mean = np.average(values, axis=0, weights=posterior)
        reconstructed_mean = np.average(values, axis=0, weights=state_reconstruction_weights)
        record[f"{name}_posterior_mean_mm"] = float(np.mean(posterior_mean))
        record[f"{name}_mean_mm"] = float(np.mean(reconstructed_mean))
        for index, value in enumerate(posterior_mean, start=1):
            record[f"{name}_posterior_region_{index}_mm"] = float(value)
        for index, value in enumerate(reconstructed_mean, start=1):
            record[f"{name}_region_{index}_mm"] = float(value)
    for index, name in enumerate(names):
        posterior_mean = np.average(coefficients[:, :, index], axis=0, weights=posterior)
        reconstructed_mean = np.average(
            coefficients[:, :, index],
            axis=0,
            weights=state_reconstruction_weights,
        )
        record[f"{name}_posterior_mean"] = float(np.mean(posterior_mean))
        record[f"{name}_mean"] = float(np.mean(reconstructed_mean))
        for region, value in enumerate(posterior_mean, start=1):
            record[f"{name}_posterior_region_{region}"] = float(value)
        for region, value in enumerate(reconstructed_mean, start=1):
            record[f"{name}_region_{region}"] = float(value)
    return record
