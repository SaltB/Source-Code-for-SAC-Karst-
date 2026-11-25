from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


ParameterValue = float | int | Sequence[float] | np.ndarray


@dataclass(frozen=True)
class StepParameters:
    """Model coefficients for one monthly time step."""

    kp: float
    ku: float
    kr: float
    kd: float
    ks: float
    kf: float
    kmq: float = 0.0
    kl: float = 0.0


@dataclass(frozen=True)
class EMCParameters:
    """Fast-slow tank model coefficients.

    Each coefficient may be a scalar or a sequence with one value per time step.
    Later SAC/neural-network parameter providers can be adapted to produce the
    same eight coefficients before calling the model step.
    """

    kp: ParameterValue
    ku: ParameterValue
    kr: ParameterValue
    kd: ParameterValue
    ks: ParameterValue
    kf: ParameterValue
    kmq: ParameterValue = 0.0
    kl: ParameterValue = 0.0

    def at(self, index: int, n_steps: int) -> StepParameters:
        return StepParameters(
            kp=_value_at(self.kp, index, n_steps, "kp"),
            ku=_value_at(self.ku, index, n_steps, "ku"),
            kr=_value_at(self.kr, index, n_steps, "kr"),
            kd=_value_at(self.kd, index, n_steps, "kd"),
            ks=_value_at(self.ks, index, n_steps, "ks"),
            kf=_value_at(self.kf, index, n_steps, "kf"),
            kmq=_value_at(self.kmq, index, n_steps, "kmq"),
            kl=_value_at(self.kl, index, n_steps, "kl"),
        )


def _value_at(value: ParameterValue, index: int, n_steps: int, name: str) -> float:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return float(arr)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a scalar or 1-D sequence.")
    if len(arr) != n_steps:
        raise ValueError(f"{name} length {len(arr)} does not match n_steps {n_steps}.")
    return float(arr[index])
