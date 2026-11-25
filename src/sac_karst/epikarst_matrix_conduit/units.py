from __future__ import annotations

import numpy as np


def mm_month_to_m3s(q_mm_month, area_km2: float, days_in_month):
    """Convert depth-equivalent monthly discharge to mean volumetric discharge.

    Parameters
    ----------
    q_mm_month:
        Depth-equivalent discharge, mm/month.
    area_km2:
        Catchment area, km2.
    days_in_month:
        Number of days in each monthly time step.
    """

    return np.asarray(q_mm_month, dtype=float) * area_km2 / (
        86.4 * np.asarray(days_in_month, dtype=float)
    )
