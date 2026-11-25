from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sac_karst.sac.features import SACFeatureDataset
from sac_karst.sac.parameterization import SACParameterization
from sac_karst.epikarst_matrix_conduit.interface import RegionalTankModel


@dataclass(frozen=True)
class FeatureNormalizer:
    """Mean/std normalizer for flat SAC observation vectors.

    All regions share one mean/std pair for the same feature name so regional
    differences remain visible after normalization.
    """

    mean: np.ndarray
    std: np.ndarray
    names: list[str]
    eps: float = 1e-6

    @classmethod
    def fit_from_dataset(
        cls,
        dataset: SACFeatureDataset,
        parameterization: SACParameterization,
        tank_model: RegionalTankModel,
        *,
        indices: Sequence[int] | np.ndarray | None = None,
        discharge_history_lags: tuple[int, ...] = (),
        precipitation_history_lags: tuple[int, ...] = (),
        mode: str = "dataset",
        storage_scale_fraction: float = 0.10,
        eps: float = 1e-6,
    ) -> "FeatureNormalizer":
        initial_state = tank_model.create_state(
            dataset.n_subregions,
            parameterization.initial_storages_mm,
        )
        storage_values = dict(tank_model.state_features(initial_state))
        same_month_reference = np.tile(
            np.asarray(
                [
                    getattr(parameterization, f"{name}0")
                    for name in dataset.structure.coefficient_names
                ],
                dtype=float,
            ),
            (dataset.n_subregions, 1),
        )
        global_same_month_reference = np.asarray(
            [
                getattr(parameterization, f"{name}0")
                for name in dataset.structure.model_spec.global_parameter_names
            ],
            dtype=float,
        )
        step_indices = range(len(dataset.dates)) if indices is None else [int(index) for index in indices]
        rows = []
        for step_index in step_indices:
            rows.append(
                dataset.state_vector(
                    step_index,
                    storage_values=storage_values,
                    same_month_reference=same_month_reference,
                    global_same_month_reference=global_same_month_reference,
                    discharge_history_lags=discharge_history_lags,
                    precipitation_history_lags=precipitation_history_lags,
                )
            )
        if not rows:
            raise ValueError("Cannot fit SAC feature normalizer on an empty date slice.")
        matrix = np.vstack(rows).astype(float)
        names = dataset.observation_feature_names(
            discharge_history_lags,
            precipitation_history_lags,
        )
        normalization_groups = dataset.observation_normalization_groups(
            discharge_history_lags,
            precipitation_history_lags,
        )
        mean, std = _shared_feature_mean_std(matrix, normalization_groups, eps)
        if mode == "physical":
            mean, std = _physical_feature_mean_std(
                mean, std, names, parameterization, storage_scale_fraction, eps
            )
        elif mode != "dataset":
            raise ValueError("Feature normalization mode must be 'dataset' or 'physical'.")
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32), names=names, eps=eps)

    @classmethod
    def from_state_dict(cls, state: dict) -> "FeatureNormalizer":
        return cls(
            mean=np.asarray(state["mean"], dtype=np.float32),
            std=np.asarray(state["std"], dtype=np.float32),
            names=list(state["names"]),
            eps=float(state.get("eps", 1e-6)),
        )

    def state_dict(self) -> dict:
        return {
            "mean": self.mean.copy(),
            "std": self.std.copy(),
            "names": list(self.names),
            "eps": float(self.eps),
        }

    def transform(self, observation) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32)
        return ((obs - self.mean) / self.std).astype(np.float32)

    def inverse_transform(self, observation) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32)
        return (obs * self.std + self.mean).astype(np.float32)

    def summary_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "feature": self.names,
                "mean": self.mean,
                "std": self.std,
            }
        )


def _shared_feature_mean_std(
    matrix: np.ndarray,
    normalization_groups: list[str | None],
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    if matrix.shape[1] != len(normalization_groups):
        raise ValueError("Normalization groups must align with observation columns.")
    mean = np.zeros(matrix.shape[1], dtype=float)
    std = np.ones(matrix.shape[1], dtype=float)
    for indices in _normalization_group_indices(normalization_groups).values():
        values = matrix[:, indices].reshape(-1)
        feature_mean = float(values.mean())
        feature_std = float(values.std())
        if not np.isfinite(feature_std) or feature_std < eps:
            feature_std = 1.0
        mean[indices] = feature_mean
        std[indices] = feature_std
    return mean, std


def _normalization_group_indices(
    normalization_groups: list[str | None],
) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for index, group in enumerate(normalization_groups):
        if group is not None:
            groups.setdefault(group, []).append(index)
    return groups


def _physical_feature_mean_std(
    mean: np.ndarray,
    std: np.ndarray,
    names: list[str],
    parameterization: SACParameterization,
    storage_scale_fraction: float,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale dynamic storage and coefficient-reference inputs physically."""
    if not np.isfinite(storage_scale_fraction) or storage_scale_fraction <= 0:
        raise ValueError("storage_scale_fraction must be finite and positive.")
    resolved_mean = mean.copy()
    resolved_std = std.copy()
    for index, feature_name in enumerate(names):
        local_name = feature_name.split("__", 1)[-1]
        if local_name in parameterization.initial_storages_mm:
            center = float(parameterization.initial_storages_mm[local_name])
            resolved_mean[index] = center
            resolved_std[index] = max(
                abs(center) * storage_scale_fraction,
                1.0,
                eps,
            )
            continue
        suffix = "_same_month_reference"
        if local_name.endswith(suffix):
            parameter_name = local_name[: -len(suffix)]
            if parameter_name in parameterization.bounds:
                bound = parameterization.bounds[parameter_name]
                resolved_mean[index] = float(
                    parameterization.initial_coefficients[parameter_name]
                )
                resolved_std[index] = max(
                    (float(bound.upper) - float(bound.lower)) / 2.0,
                    eps,
                )
    return resolved_mean, resolved_std
