from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ParticleFilterConfig:
    n_particles: int = 128
    observation_error_scale_m3s: float | None = None
    minimum_observation_error_scale_m3s: float = 0.05
    resample_ess_ratio: float = 0.5
    forecast_quantiles: tuple[float, ...] = (0.05, 0.5, 0.95)
    seed: int = 42
    particle_forecast_weight: float = 1.0
    mixed_forecast_reference: str = "persistence"
    mixed_forecast_linear_ar_lags: int = 12
    mixed_state_reconstruction: str = "pseudo_observation"
    observation_likelihood: str = "gaussian"
    student_t_degrees_of_freedom: float = 3.0
    weight_update_mode: str = "sequential"

    def __post_init__(self) -> None:
        if self.n_particles < 2:
            raise ValueError("n_particles must be at least 2.")
        if (
            self.observation_error_scale_m3s is not None
            and self.observation_error_scale_m3s <= 0.0
        ):
            raise ValueError("observation_error_scale_m3s must be positive or null.")
        if self.minimum_observation_error_scale_m3s <= 0.0:
            raise ValueError("minimum_observation_error_scale_m3s must be positive.")
        if not 0.0 < self.resample_ess_ratio <= 1.0:
            raise ValueError("resample_ess_ratio must lie in (0, 1].")
        if not self.forecast_quantiles:
            raise ValueError("forecast_quantiles must not be empty.")
        if any(not 0.0 < value < 1.0 for value in self.forecast_quantiles):
            raise ValueError("forecast_quantiles must lie strictly between 0 and 1.")
        if tuple(sorted(set(self.forecast_quantiles))) != self.forecast_quantiles:
            raise ValueError("forecast_quantiles must be sorted and unique.")
        if not 0.0 <= self.particle_forecast_weight <= 1.0:
            raise ValueError("particle_forecast_weight must lie in [0, 1].")
        if self.mixed_forecast_reference not in {"persistence", "linear_ar"}:
            raise ValueError(
                "mixed_forecast_reference must be 'persistence' or 'linear_ar'."
            )
        if self.mixed_forecast_linear_ar_lags < 1:
            raise ValueError("mixed_forecast_linear_ar_lags must be positive.")
        if self.mixed_state_reconstruction not in {"prior", "pseudo_observation"}:
            raise ValueError(
                "mixed_state_reconstruction must be 'prior' or 'pseudo_observation'."
            )
        if self.observation_likelihood not in {"gaussian", "student_t", "laplace"}:
            raise ValueError("observation_likelihood must be 'gaussian', 'student_t', or 'laplace'.")
        if not np.isfinite(self.student_t_degrees_of_freedom) or self.student_t_degrees_of_freedom <= 0.0:
            raise ValueError("student_t_degrees_of_freedom must be finite and positive.")
        if self.weight_update_mode not in {"sequential", "instantaneous"}:
            raise ValueError("weight_update_mode must be 'sequential' or 'instantaneous'.")


@dataclass(frozen=True)
class LinearAutoregressiveForecaster:
    """Training-period-only standardized linear AR predictor for causal mixing."""

    intercept: float
    coefficients: np.ndarray
    means: np.ndarray
    scales: np.ndarray

    def predict(self, observed_discharge, step_index: int) -> float | None:
        observed = np.asarray(observed_discharge, dtype=float).reshape(-1)
        lag_count = len(self.coefficients)
        if step_index < lag_count:
            return None
        features = observed[step_index - np.arange(1, lag_count + 1)]
        if not np.isfinite(features).all():
            return None
        standardized = (features - self.means) / self.scales
        return float(self.intercept + standardized @ self.coefficients)


def fit_linear_autoregressive_forecaster(
    observed_discharge,
    fit_indices,
    lag_months: int,
) -> LinearAutoregressiveForecaster:
    """Fit Q(t) from Q(t-1)...Q(t-lag_months) using only the supplied rows."""

    observed = np.asarray(observed_discharge, dtype=float).reshape(-1)
    indices = np.asarray(fit_indices, dtype=int).reshape(-1)
    if lag_months < 1:
        raise ValueError("lag_months must be positive.")
    if not np.isfinite(observed).all():
        raise ValueError("observed_discharge must contain only finite values.")
    valid_indices = indices[indices >= lag_months]
    if not len(valid_indices):
        raise ValueError("Not enough training observations for the requested AR lag count.")
    features = np.stack(
        [observed[index - np.arange(1, lag_months + 1)] for index in valid_indices]
    )
    target = observed[valid_indices]
    means = features.mean(axis=0)
    scales = features.std(axis=0)
    scales[scales == 0.0] = 1.0
    standardized = (features - means) / scales
    design = np.column_stack([np.ones(len(standardized)), standardized])
    fitted, *_ = np.linalg.lstsq(design, target, rcond=None)
    return LinearAutoregressiveForecaster(
        intercept=float(fitted[0]),
        coefficients=np.asarray(fitted[1:], dtype=float),
        means=means,
        scales=scales,
    )
def normalized_weights(weights) -> np.ndarray:
    values = np.asarray(weights, dtype=float).reshape(-1)
    if not len(values):
        raise ValueError("weights must not be empty.")
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("weights must contain finite non-negative values.")
    total = float(np.sum(values))
    if total <= 0.0:
        raise ValueError("weights must have a positive sum.")
    return values / total


def effective_sample_size(weights) -> float:
    values = normalized_weights(weights)
    return float(1.0 / np.sum(values**2))


def gaussian_posterior_weights(
    prior_weights,
    simulated_discharge,
    observed_discharge: float,
    observation_error_scale: float,
) -> np.ndarray:
    prior = normalized_weights(prior_weights)
    simulated = np.asarray(simulated_discharge, dtype=float).reshape(-1)
    observed = float(observed_discharge)
    scale = float(observation_error_scale)
    if len(simulated) != len(prior):
        raise ValueError("simulated_discharge and prior_weights must have the same length.")
    if not np.isfinite(simulated).all() or not np.isfinite(observed):
        raise ValueError("Discharge values must be finite.")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("observation_error_scale must be finite and positive.")
    log_weights = np.log(np.maximum(prior, np.finfo(float).tiny))
    log_weights -= 0.5 * ((simulated - observed) / scale) ** 2
    log_weights -= float(np.max(log_weights))
    return normalized_weights(np.exp(log_weights))


def student_t_posterior_weights(
    prior_weights,
    simulated_discharge,
    observed_discharge: float,
    observation_error_scale: float,
    degrees_of_freedom: float,
) -> np.ndarray:
    prior = normalized_weights(prior_weights)
    simulated = np.asarray(simulated_discharge, dtype=float).reshape(-1)
    observed = float(observed_discharge)
    scale = float(observation_error_scale)
    dof = float(degrees_of_freedom)
    if len(simulated) != len(prior):
        raise ValueError("simulated_discharge and prior_weights must have the same length.")
    if not np.isfinite(simulated).all() or not np.isfinite(observed):
        raise ValueError("Discharge values must be finite.")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("observation_error_scale must be finite and positive.")
    if not np.isfinite(dof) or dof <= 0.0:
        raise ValueError("degrees_of_freedom must be finite and positive.")
    residual_squared = ((simulated - observed) / scale) ** 2
    log_weights = np.log(np.maximum(prior, np.finfo(float).tiny))
    log_weights -= 0.5 * (dof + 1.0) * np.log1p(residual_squared / dof)
    log_weights -= float(np.max(log_weights))
    return normalized_weights(np.exp(log_weights))


def laplace_posterior_weights(
    prior_weights,
    simulated_discharge,
    observed_discharge: float,
    observation_error_scale: float,
) -> np.ndarray:
    prior = normalized_weights(prior_weights)
    simulated = np.asarray(simulated_discharge, dtype=float).reshape(-1)
    observed = float(observed_discharge)
    scale = float(observation_error_scale)
    if len(simulated) != len(prior):
        raise ValueError("simulated_discharge and prior_weights must have the same length.")
    if not np.isfinite(simulated).all() or not np.isfinite(observed):
        raise ValueError("Discharge values must be finite.")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("observation_error_scale must be finite and positive.")
    log_weights = np.log(np.maximum(prior, np.finfo(float).tiny))
    log_weights -= np.abs(simulated - observed) / scale
    log_weights -= float(np.max(log_weights))
    return normalized_weights(np.exp(log_weights))


def observation_posterior_weights(
    prior_weights,
    simulated_discharge,
    observed_discharge: float,
    observation_error_scale: float,
    *,
    likelihood: str,
    student_t_degrees_of_freedom: float,
) -> np.ndarray:
    if likelihood == "gaussian":
        return gaussian_posterior_weights(
            prior_weights,
            simulated_discharge,
            observed_discharge,
            observation_error_scale,
        )
    if likelihood == "student_t":
        return student_t_posterior_weights(
            prior_weights,
            simulated_discharge,
            observed_discharge,
            observation_error_scale,
            student_t_degrees_of_freedom,
        )
    if likelihood == "laplace":
        return laplace_posterior_weights(
            prior_weights,
            simulated_discharge,
            observed_discharge,
            observation_error_scale,
        )
    raise ValueError(f"Unsupported observation likelihood: {likelihood!r}")


def updated_observation_weights(
    prior_weights,
    simulated_discharge,
    observed_discharge: float,
    observation_error_scale: float,
    *,
    weight_update_mode: str,
    likelihood: str,
    student_t_degrees_of_freedom: float,
) -> np.ndarray:
    """Apply either cumulative or current-observation-only particle weighting."""

    prior = normalized_weights(prior_weights)
    if weight_update_mode == "instantaneous":
        prior = np.full(len(prior), 1.0 / len(prior), dtype=float)
    elif weight_update_mode != "sequential":
        raise ValueError(
            "weight_update_mode must be 'sequential' or 'instantaneous'."
        )
    return observation_posterior_weights(
        prior,
        simulated_discharge,
        observed_discharge,
        observation_error_scale,
        likelihood=likelihood,
        student_t_degrees_of_freedom=student_t_degrees_of_freedom,
    )


def mixed_forecast_reference(
    config: ParticleFilterConfig,
    observed_discharge,
    step_index: int,
    linear_ar_forecaster: LinearAutoregressiveForecaster | None = None,
) -> float | None:
    """Return the causal non-particle component used in the mixed forecast."""

    observed = np.asarray(observed_discharge, dtype=float).reshape(-1)
    if config.mixed_forecast_reference == "persistence":
        return float(observed[step_index - 1]) if step_index > 0 else None
    if linear_ar_forecaster is None:
        raise ValueError("linear_ar mixing requires a fitted LinearAutoregressiveForecaster.")
    return linear_ar_forecaster.predict(observed, step_index)


def mix_particle_forecast_with_reference(
    particle_forecast,
    reference_forecast: float | None,
    particle_forecast_weight: float,
):
    """Mix a causal particle forecast with a causal external reference forecast."""

    forecast = np.asarray(particle_forecast, dtype=float)
    if reference_forecast is None:
        return forecast
    return (
        float(particle_forecast_weight) * forecast
        + (1.0 - float(particle_forecast_weight)) * float(reference_forecast)
    )


def translate_particle_quantiles_to_mixed_forecast(
    particle_quantiles,
    particle_forecast: float,
    mixed_forecast: float,
) -> np.ndarray:
    """Preserve particle interval width while centering it on a mixed forecast."""

    quantiles = np.asarray(particle_quantiles, dtype=float)
    return quantiles + (float(mixed_forecast) - float(particle_forecast))


def mix_particle_forecast_with_persistence(
    particle_forecast,
    previous_observed_discharge: float | None,
    particle_forecast_weight: float,
):
    """Compatibility wrapper for callers that explicitly need persistence mixing."""

    return mix_particle_forecast_with_reference(
        particle_forecast,
        previous_observed_discharge,
        particle_forecast_weight,
    )


def weighted_quantile(values, weights, quantiles) -> np.ndarray:
    samples = np.asarray(values, dtype=float).reshape(-1)
    probabilities = normalized_weights(weights)
    requested = np.asarray(quantiles, dtype=float).reshape(-1)
    if len(samples) != len(probabilities):
        raise ValueError("values and weights must have the same length.")
    if not np.isfinite(samples).all():
        raise ValueError("values must be finite.")
    if np.any(requested < 0.0) or np.any(requested > 1.0):
        raise ValueError("quantiles must lie in [0, 1].")
    order = np.argsort(samples, kind="stable")
    sorted_values = samples[order]
    cumulative = np.cumsum(probabilities[order])
    cumulative[-1] = 1.0
    indices = np.searchsorted(cumulative, requested, side="left")
    return sorted_values[np.minimum(indices, len(sorted_values) - 1)]


def systematic_resample(weights, rng: np.random.Generator) -> np.ndarray:
    probabilities = normalized_weights(weights)
    positions = (float(rng.random()) + np.arange(len(probabilities))) / len(probabilities)
    cumulative = np.cumsum(probabilities)
    cumulative[-1] = 1.0
    return np.searchsorted(cumulative, positions, side="left").astype(int)


def robust_observation_error_scale(residuals, minimum_scale: float) -> float:
    values = np.asarray(residuals, dtype=float).reshape(-1)
    floor = float(minimum_scale)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("residuals must contain finite values.")
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("minimum_scale must be finite and positive.")
    median = float(np.median(values))
    scale = 1.4826 * float(np.median(np.abs(values - median)))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = float(np.std(values, ddof=0))
    return max(scale, floor)
