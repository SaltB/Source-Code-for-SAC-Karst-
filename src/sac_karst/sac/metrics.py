from __future__ import annotations

import numpy as np
import pandas as pd


def kling_gupta_efficiency(simulated, observed) -> float:
    simulated = np.asarray(simulated, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if len(observed) <= 1:
        return np.nan
    sim_std = float(np.std(simulated, ddof=0))
    obs_std = float(np.std(observed, ddof=0))
    obs_mean = float(np.mean(observed))
    if sim_std <= 0.0 or obs_std <= 0.0 or obs_mean == 0.0:
        return np.nan
    correlation = float(np.corrcoef(simulated, observed)[0, 1])
    alpha = sim_std / obs_std
    beta = float(np.mean(simulated)) / obs_mean
    if not np.isfinite([correlation, alpha, beta]).all():
        return np.nan
    return float(
        1.0
        - np.sqrt(
            (correlation - 1.0) ** 2
            + (alpha - 1.0) ** 2
            + (beta - 1.0) ** 2
        )
    )


def discharge_metrics(history: pd.DataFrame) -> dict[str, float]:
    if history.empty:
        return {
            "rmse": np.nan,
            "mae": np.nan,
            "nse": np.nan,
            "bias": np.nan,
            "pbias": np.nan,
            "r": np.nan,
            "kge": np.nan,
        }
    simulated = history["Qsim_m3s"].to_numpy(dtype=float)
    observed = history["Qobs_m3s"].to_numpy(dtype=float)
    residual = simulated - observed
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    denominator = float(np.sum((observed - np.mean(observed)) ** 2))
    nse = float(1.0 - np.sum(residual**2) / denominator) if denominator > 0 else np.nan
    bias = float(np.mean(residual))
    observed_sum = float(np.sum(observed))
    pbias = float(100.0 * np.sum(residual) / observed_sum) if observed_sum != 0 else np.nan
    r = (
        float(np.corrcoef(simulated, observed)[0, 1])
        if len(observed) > 1 and np.std(simulated) > 0 and np.std(observed) > 0
        else np.nan
    )
    sim_mean = float(np.mean(simulated))
    obs_mean = float(np.mean(observed))
    sim_std = float(np.std(simulated, ddof=0))
    obs_std = float(np.std(observed, ddof=0))
    alpha = sim_std / obs_std if obs_std > 0 else np.nan
    beta = sim_mean / obs_mean if obs_mean != 0 else np.nan
    kge = kling_gupta_efficiency(simulated, observed)
    return {
        "rmse": rmse,
        "mae": mae,
        "nse": nse,
        "bias": bias,
        "pbias": pbias,
        "r": r,
        "kge": kge,
    }


def discharge_metrics_table(
    case: str,
    train_history: pd.DataFrame,
    validation_history: pd.DataFrame,
    test_history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    histories = [("train", train_history), ("validation", validation_history)]
    if test_history is not None:
        histories.append(("test", test_history))
    return pd.DataFrame(
        [
            {"case": case, "period": period, **discharge_metrics(history)}
            for period, history in histories
        ]
    )


def scale_annual_discharge_amplitude(
    train: pd.Series, validation: pd.Series
) -> tuple[pd.Series, float]:
    """Match mean calendar-year peak-to-trough ranges without changing annual means."""
    def annual_range(series: pd.Series) -> tuple[float, pd.Series]:
        months = series.index.to_period("M")
        grouped = series.groupby(months.year)
        if (
            series.empty
            or not months.is_unique
            or not grouped.size().eq(12).all()
            or not np.isfinite(series.to_numpy()).all()
        ):
            raise ValueError("Amplitude scaling requires complete calendar years of monthly discharge.")
        return float((grouped.max() - grouped.min()).mean()), grouped.transform("mean")

    train_range, _ = annual_range(train)
    validation_range, validation_mean = annual_range(validation)
    if train_range <= 0 or validation_range <= 0:
        raise ValueError("Amplitude scaling requires nonzero mean annual discharge ranges.")
    factor = train_range / validation_range
    return validation_mean + factor * (validation - validation_mean), factor


def restored_actual_history(history: pd.DataFrame) -> pd.DataFrame:
    """Convert a natural-target rollout into actual-discharge evaluation columns."""

    if history.empty:
        return history.copy()
    required = {"Qactual_m3s", "Qsim_restored_actual_m3s"}
    missing = sorted(required - set(history.columns))
    if missing:
        raise ValueError(f"Cannot restore actual-discharge history; missing columns: {missing}")
    restored = history.copy()
    restored["Qsim_m3s"] = restored["Qsim_restored_actual_m3s"]
    restored["Qobs_m3s"] = restored["Qactual_m3s"]
    restored["evaluation_basis"] = "restored_actual"
    return restored


def restored_actual_metrics_table(
    case: str,
    train_history: pd.DataFrame,
    validation_history: pd.DataFrame,
    test_history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    table = discharge_metrics_table(
        case,
        train_history,
        validation_history,
        test_history,
    )
    histories = [train_history, validation_history]
    if test_history is not None:
        histories.append(test_history)
    table["negative_qsim_count"] = [
        int((history["Qsim_m3s"] < 0.0).sum()) if not history.empty else 0
        for history in histories
    ]
    return table
