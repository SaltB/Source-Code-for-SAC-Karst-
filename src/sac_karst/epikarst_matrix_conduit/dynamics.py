from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EMCStepResult:
    effective_precipitation: np.ndarray
    upper_input: np.ndarray
    concentrated_recharge_generated: np.ndarray
    upper_pre: np.ndarray
    recharge: np.ndarray
    matrix_recharge: np.ndarray
    conduit_recharge: np.ndarray
    upper_next: np.ndarray
    slow_pre: np.ndarray
    slow_after_net_loss: np.ndarray
    slow_exchange: np.ndarray
    matrix_direct_discharge: np.ndarray
    matrix_to_conduit_exchange: np.ndarray
    slow_net_loss: np.ndarray
    slow_next: np.ndarray
    net_loss: np.ndarray
    conduit_pre: np.ndarray
    conduit_discharge: np.ndarray
    conduit_next: np.ndarray
    qsim_mm: np.ndarray


def emc_tank_step(
    precipitation_mm,
    upper_storage,
    slow_storage,
    conduit_storage,
    coefficients,
    *,
    upper_tank_update_order: str = "release_then_recharge",
) -> EMCStepResult:
    """Advance the upper, matrix, and conduit tanks by one step."""

    coeffs = np.asarray(coefficients, dtype=float)
    kp, ku, kr, kd, ks, kf, kmq, kl = [coeffs[..., i] for i in range(8)]
    precipitation = np.asarray(precipitation_mm, dtype=float)
    upper = np.asarray(upper_storage, dtype=float)
    slow = np.asarray(slow_storage, dtype=float)
    conduit = np.asarray(conduit_storage, dtype=float)
    expected_shape = np.broadcast_shapes(upper.shape, precipitation.shape, coeffs.shape[:-1])
    if slow.shape != expected_shape:
        raise ValueError(
            "slow_storage shape must match the regional state shape; "
            f"expected {expected_shape}, got {slow.shape}."
        )
    if upper_tank_update_order not in {"release_then_recharge", "recharge_then_release"}:
        raise ValueError(
            "upper_tank_update_order must be 'release_then_recharge' or "
            f"'recharge_then_release', got {upper_tank_update_order!r}."
        )
    effective_precipitation = kp * precipitation
    concentrated_recharge_generated = kd * effective_precipitation
    upper_input = effective_precipitation - concentrated_recharge_generated
    if upper_tank_update_order == "release_then_recharge":
        # Current diffuse recharge becomes available to Su from the next month.
        upper_pre = upper
        recharge = ku * upper_pre
        upper_next = upper_pre - recharge + upper_input
    else:
        upper_pre = upper + upper_input
        recharge = ku * upper_pre
        upper_next = upper_pre - recharge
    matrix_recharge = kr * recharge
    conduit_recharge = (1.0 - kr) * recharge

    # Matrix exchange and net loss are both computed from storage available
    # before either withdrawal.
    slow_base = slow + matrix_recharge
    slow_net_loss = kl * slow_base
    slow_after_net_loss = slow_base - slow_net_loss
    slow_pre = slow_base
    slow_exchange = ks * slow_pre
    matrix_direct_discharge = kmq * slow_exchange
    matrix_to_conduit_exchange = slow_exchange - matrix_direct_discharge
    slow_next = slow_pre - slow_net_loss - slow_exchange

    conduit_pre = conduit + conduit_recharge + matrix_to_conduit_exchange
    conduit_discharge = kf * conduit_pre
    conduit_next = (
        conduit_pre
        - conduit_discharge
        + concentrated_recharge_generated
    )
    net_loss = slow_net_loss

    return EMCStepResult(
        effective_precipitation=effective_precipitation,
        upper_input=upper_input,
        concentrated_recharge_generated=concentrated_recharge_generated,
        upper_pre=upper_pre,
        recharge=recharge,
        matrix_recharge=matrix_recharge,
        conduit_recharge=conduit_recharge,
        upper_next=upper_next,
        slow_pre=slow_pre,
        slow_after_net_loss=slow_after_net_loss,
        slow_exchange=slow_exchange,
        slow_net_loss=slow_net_loss,
        slow_next=slow_next,
        net_loss=net_loss,
        conduit_pre=conduit_pre,
        conduit_discharge=conduit_discharge,
        conduit_next=conduit_next,
        matrix_direct_discharge=matrix_direct_discharge,
        matrix_to_conduit_exchange=matrix_to_conduit_exchange,
        qsim_mm=matrix_direct_discharge + conduit_discharge,
    )
