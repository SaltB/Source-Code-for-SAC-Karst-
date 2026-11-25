from __future__ import annotations

from dataclasses import replace
from typing import Mapping

import numpy as np

from sac_karst.epikarst_matrix_conduit.parameters import StepParameters


def validate_step_parameters(
    params: StepParameters,
    *,
    min_kf_minus_ks: float | None = 1e-4,
) -> None:
    for name, value in params.__dict__.items():
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0, 1], got {value}.")

    if params.ks + params.kl > 1 + 1e-12:
        raise ValueError(
            f"Matrix depletion constraint violated: ks + kl = {params.ks + params.kl} > 1."
        )

    if (
        min_kf_minus_ks is not None
        and params.kf - params.ks < min_kf_minus_ks
    ):
        raise ValueError(
            "Conduit drainage coefficient must exceed matrix exchange coefficient by at "
            f"least {min_kf_minus_ks}: kf={params.kf}, ks={params.ks}."
        )


def clip_step_parameters(
    params: StepParameters,
    *,
    epsilon: float = 1e-6,
    min_kf_minus_ks: float | None = 1e-4,
) -> StepParameters:
    """Clip coefficients into the model's physical domain.

    This is useful for future dynamic parameter generators. For calibrated
    production runs, `validate_step_parameters` is often preferable because it
    exposes infeasible parameter proposals directly.
    """

    clipped = StepParameters(
        kp=float(np.clip(params.kp, 0, 1)),
        ku=float(np.clip(params.ku, 0, 1)),
        kr=float(np.clip(params.kr, 0, 1)),
        kd=float(np.clip(params.kd, 0, 1)),
        ks=float(np.clip(params.ks, 0, 1 - epsilon)),
        kf=float(np.clip(params.kf, 0, 1)),
        kmq=float(np.clip(params.kmq, 0, 1)),
        kl=float(np.clip(params.kl, 0, 1)),
    )
    if min_kf_minus_ks is not None:
        clipped = replace(
            clipped,
            ks=min(clipped.ks, 1.0 - min_kf_minus_ks),
            kf=min(1.0, max(clipped.kf, clipped.ks + min_kf_minus_ks)),
        )
    if clipped.kl + clipped.ks > 1:
        clipped = replace(clipped, kl=max(0.0, 1.0 - clipped.ks))
    return clipped


def constrain_coefficient_matrix(
    coefficients: np.ndarray,
    names: tuple[str, ...],
    epsilon: float = 1e-6,
    min_kf_minus_ks: float | None = 1e-4,
) -> np.ndarray:
    """Project regional fast-slow coefficients into the physical model domain."""

    values = np.asarray(coefficients, dtype=float).copy()
    if values.shape[-1] != len(names):
        raise ValueError(f"Expected {len(names)} coefficient columns, got {values.shape[-1]}.")
    indices = {name: index for index, name in enumerate(names)}
    values = np.clip(values, 0.0, 1.0)
    if min_kf_minus_ks is not None:
        ks, kf = (indices[name] for name in ("ks", "kf"))
        values[..., ks] = np.minimum(values[..., ks], 1.0 - min_kf_minus_ks)
        values[..., kf] = np.minimum(
            np.maximum(values[..., kf], values[..., ks] + min_kf_minus_ks),
            1.0,
        )
    if "kl" in indices:
        kl = indices["kl"]
        ks = indices["ks"]
        values[..., kl] = np.minimum(
            values[..., kl],
            np.maximum(0.0, 1.0 - values[..., ks] - epsilon),
        )
    return values


def coefficient_matrix_feasible_mask(
    coefficients: np.ndarray,
    names: tuple[str, ...],
    *,
    kl: float,
    min_kf_minus_ks: float | None = 1e-4,
) -> np.ndarray:
    """Return the physical-feasibility mask for static-calibration candidates."""

    values = np.asarray(coefficients, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(names):
        raise ValueError(f"coefficients must have shape (n, {len(names)}), got {values.shape}.")
    indices = {name: index for index, name in enumerate(names)}
    feasible = np.isfinite(values).all(axis=1)
    if min_kf_minus_ks is not None:
        feasible &= (
            values[:, indices["kf"]] - values[:, indices["ks"]] >= min_kf_minus_ks
        )
    feasible &= values[:, indices["ks"]] + kl <= 1.0
    return feasible


def make_slsqp_constraints(
    names: tuple[str, ...],
    *,
    kl: float,
    min_kf_minus_ks: float | None = 1e-4,
) -> list[dict[str, object]]:
    """Build SLSQP inequalities from the same fast-slow constraint definition."""

    indices = {name: index for index, name in enumerate(names)}
    constraints: list[dict[str, object]] = []
    if min_kf_minus_ks is not None:
        ks_index = indices["ks"]
        kf_index = indices["kf"]
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda x: float(x[kf_index] - x[ks_index] - min_kf_minus_ks),
            }
        )
    ks_index = indices["ks"]
    constraints.append({"type": "ineq", "fun": lambda x: float(1.0 - x[ks_index] - kl)})
    return constraints


def validate_coefficient_bounds(
    bounds: Mapping[str, tuple[float, float]],
    *,
    min_kf_minus_ks: float | None = 1e-4,
) -> None:
    """Validate that every point in configured bounds satisfies model constraints."""

    if min_kf_minus_ks is not None:
        if bounds["kf"][0] - bounds["ks"][1] < min_kf_minus_ks:
            raise ValueError(
                "parameterization requires coefficient_bounds.kf lower - "
                "coefficient_bounds.ks upper >= model.constraints.min_kf_minus_ks."
            )
    if "kl" not in bounds:
        return
    if bounds["ks"][1] + bounds["kl"][1] > 1.0:
        raise ValueError(
            "parameterization requires coefficient_bounds.ks upper + "
            "coefficient_bounds.kl upper <= 1."
        )
