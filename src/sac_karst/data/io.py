from __future__ import annotations

from pathlib import Path

import pandas as pd


def find_static_attributes_path(data_dir: str | Path = "data") -> Path:
    """Find the static attributes CSV by schema instead of filename."""

    for path in Path(data_dir).glob("*.csv"):
        try:
            header = pd.read_csv(path, nrows=0)
        except Exception:
            continue
        if "attribute" in header.columns:
            return path
    raise FileNotFoundError("Could not find static attributes CSV with an 'attribute' column.")
