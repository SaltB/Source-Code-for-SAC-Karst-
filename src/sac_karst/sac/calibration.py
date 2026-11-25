from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class InitialCenterCalibration:
    """Model-independent artifacts produced by static initial-center calibration."""

    values: dict[str, float]
    summary: pd.DataFrame
    natural_hydrograph: pd.DataFrame
    grid_search: pd.DataFrame
    refinement: pd.DataFrame
