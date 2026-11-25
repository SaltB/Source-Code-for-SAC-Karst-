from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from sac_karst.sac.parameterization import SACParameterization


@dataclass
class LatentCoefficientController:
    """Map SAC actions to physical coefficients with configurable same-month references."""

    parameterization: SACParameterization
    n_subregions: int
    parameter_names: tuple[str, ...] | None = None
    smooth_without_history: bool = False
    eps: float = 1e-6
    same_month_reference_mode: str = "previous_year"
    same_month_reference_window_years: int = 3
    same_month_update_rate: dict[str, float] | None = None
    same_month_max_update_rate: dict[str, float] | None = None
    parameter_constraint: Callable[[np.ndarray, float], np.ndarray] | None = None

    def __post_init__(self) -> None:
        self.names = (
            self.parameterization.structure.coefficient_names
            if self.parameter_names is None
            else tuple(self.parameter_names)
        )
        self.same_month_reference_mode = str(self.same_month_reference_mode).strip().lower()
        if self.same_month_reference_mode not in {"previous_year", "rolling_mean"}:
            raise ValueError("same_month_reference_mode must be 'previous_year' or 'rolling_mean'.")
        self.same_month_reference_window_years = int(self.same_month_reference_window_years)
        if self.same_month_reference_window_years <= 0:
            raise ValueError("same_month_reference_window_years must be positive.")
        self.history_capacity_months = (
            12
            if self.same_month_reference_mode == "previous_year"
            else 12 * self.same_month_reference_window_years
        )
        if self.same_month_update_rate is None:
            raise ValueError("same_month_update_rate must be provided by SACEnvironmentConfig.")
        update_rate = self.same_month_update_rate
        missing = sorted(set(self.names) - set(update_rate))
        extra = sorted(set(update_rate) - set(self.names))
        if missing or extra:
            raise ValueError(f"same_month_update_rate keys must match {self.names}; missing={missing}, extra={extra}.")
        self.update_rate = np.asarray([float(update_rate[name]) for name in self.names], dtype=float)
        if np.any(self.update_rate < 0) or np.any(self.update_rate > 1):
            raise ValueError("All same-month coefficient update rates must be in [0, 1].")
        if self.same_month_max_update_rate is None:
            self.max_update_rate = self.update_rate.copy()
        else:
            max_update_rate = self.same_month_max_update_rate
            missing = sorted(set(self.names) - set(max_update_rate))
            extra = sorted(set(max_update_rate) - set(self.names))
            if missing or extra:
                raise ValueError(
                    f"same_month_max_update_rate keys must match {self.names}; "
                    f"missing={missing}, extra={extra}."
                )
            self.max_update_rate = np.asarray(
                [float(max_update_rate[name]) for name in self.names],
                dtype=float,
            )
            if np.any(self.max_update_rate < self.update_rate) or np.any(self.max_update_rate > 1):
                raise ValueError("Maximum update rates must be between the base update rates and 1.")
        self.lower = np.asarray(
            [self.parameterization.bounds[name].lower for name in self.names],
            dtype=float,
        )
        self.upper = np.asarray(
            [self.parameterization.bounds[name].upper for name in self.names],
            dtype=float,
        )
        self.initial = np.asarray(
            [getattr(self.parameterization, f"{name}0") for name in self.names],
            dtype=float,
        )
        self._initial_matrix = np.tile(self.initial, (self.n_subregions, 1))
        self.reset()

    def reset(self, coefficient_history=None) -> None:
        self._effective_update_rate = np.ones((self.n_subregions, len(self.names)), dtype=float)
        if coefficient_history is None:
            self._history = np.empty((0, self.n_subregions, len(self.names)), dtype=float)
            return
        history = np.asarray(coefficient_history, dtype=float)
        expected_tail = (self.n_subregions, len(self.names))
        if history.ndim != 3 or history.shape[1:] != expected_tail:
            raise ValueError(
                "coefficient_history must have shape "
                f"(n_months, {self.n_subregions}, {len(self.names)}), got {history.shape}."
            )
        if len(history) > self.history_capacity_months:
            raise ValueError(
                "coefficient_history cannot contain more than "
                f"{self.history_capacity_months} months for the configured reference mode."
            )
        self._history = np.stack(
            [self._constrain(month) for month in history],
            axis=0,
        ) if len(history) else np.empty((0, *expected_tail), dtype=float)

    def restore_snapshot(self, coefficient_history) -> None:
        """Restore a controller history produced by ``coefficient_history`` without reconstraining it."""

        self._effective_update_rate = np.ones((self.n_subregions, len(self.names)), dtype=float)
        if coefficient_history is None:
            self._history = np.empty((0, self.n_subregions, len(self.names)), dtype=float)
            return
        history = np.asarray(coefficient_history, dtype=float)
        expected_tail = (self.n_subregions, len(self.names))
        if history.ndim != 3 or history.shape[1:] != expected_tail:
            raise ValueError(
                "coefficient_history must have shape "
                f"(n_months, {self.n_subregions}, {len(self.names)}), got {history.shape}."
            )
        if len(history) > self.history_capacity_months:
            raise ValueError(
                "coefficient_history cannot contain more than "
                f"{self.history_capacity_months} months for the configured reference mode."
            )
        self._history = history.copy()

    @property
    def has_same_month_reference(self) -> bool:
        return len(self._history) >= 12

    def same_month_reference(self) -> np.ndarray:
        if not self.has_same_month_reference:
            return self._initial_matrix.copy()
        if self.same_month_reference_mode == "previous_year":
            return self._history[-12].copy()
        same_month_history = self._history[-12::-12]
        return np.mean(same_month_history, axis=0)

    def coefficient_history(self) -> np.ndarray:
        return self._history.copy()

    def effective_update_rate(self) -> np.ndarray:
        return self._effective_update_rate.copy()

    def apply_action(self, action, precipitation_anomaly=None) -> np.ndarray:
        action = np.asarray(action, dtype=float).reshape(self.n_subregions, len(self.names))
        scaled = np.clip(action, -1.0, 1.0)
        target = np.where(
            scaled < 0.0,
            self.initial.reshape(1, -1) + scaled * (self.initial - self.lower).reshape(1, -1),
            self.initial.reshape(1, -1) + scaled * (self.upper - self.initial).reshape(1, -1),
        )
        target = np.clip(target, self.lower.reshape(1, -1), self.upper.reshape(1, -1))
        target = self._constrain(target)
        if self.has_same_month_reference or self.smooth_without_history:
            reference = self.same_month_reference()
            anomaly = (
                np.zeros(self.n_subregions, dtype=float)
                if precipitation_anomaly is None
                else np.asarray(precipitation_anomaly, dtype=float).reshape(self.n_subregions)
            )
            if not np.isfinite(anomaly).all() or np.any(anomaly < 0.0) or np.any(anomaly > 1.0):
                raise ValueError("precipitation_anomaly must contain finite values in [0, 1].")
            effective_update_rate = self.update_rate.reshape(1, -1) + anomaly.reshape(-1, 1) * (
                self.max_update_rate - self.update_rate
            ).reshape(1, -1)
            coefficients = (
                (1.0 - effective_update_rate) * reference
                + effective_update_rate * target
            )
        else:
            effective_update_rate = np.ones((self.n_subregions, len(self.names)), dtype=float)
            coefficients = target
        self._effective_update_rate = effective_update_rate
        coefficients = self._constrain(coefficients)
        self._history = np.concatenate([self._history, coefficients[None, :, :]], axis=0)[
            -self.history_capacity_months:
        ]
        return coefficients.copy()

    def _constrain(self, parameters: np.ndarray) -> np.ndarray:
        values = np.asarray(parameters, dtype=float)
        if self.parameter_constraint is None:
            return values.copy()
        constrained = np.asarray(self.parameter_constraint(values, self.eps), dtype=float)
        if constrained.shape != values.shape:
            raise ValueError(
                "Tank-model parameter constraint changed the parameter matrix shape."
            )
        return constrained
