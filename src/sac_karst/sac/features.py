from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from sac_karst.sac.config import SACDischargeTargetConfig, VALID_DISCHARGE_HISTORY_LAGS, VALID_DISCHARGE_HISTORY_SOURCES
from sac_karst.data import find_static_attributes_path
from sac_karst.epikarst_matrix_conduit.structure import EMCStructureConfig


STATIC_FEATURES = (
    "spring_distance_km",
    "slope_mean",
    "elevation_mean_m",
    "sand_content_weighted_mean_0_200cm",
    "hydrogeology_class_2_ordovician_karst_aquifer_ratio",
)

HYDRO_DYNAMIC_FEATURES = (
    "precipitation",
    "precipitation_lag12",
    "relative_humidity",
    "temperature",
)

WATER_USE_FEATURES = (
    "water_use_ele_trend",
)

WATER_USE_STL_PERIOD_MONTHS = 12
WATER_USE_STL_SEASONAL_MONTHS = 13
WATER_USE_STL_TREND_MONTHS = 47

WATER_USE_ELE_FILES = {
    "depth_mm": "water_use_ele_monthly_depth_mm_full.csv",
    "volume_m3": "water_use_ele_monthly.csv",
}

HUMAN_DYNAMIC_FEATURES = WATER_USE_FEATURES

DYNAMIC_FEATURES = HYDRO_DYNAMIC_FEATURES + HUMAN_DYNAMIC_FEATURES


def stl_trend(
    values: pd.DataFrame,
    *,
    period_months: int = WATER_USE_STL_PERIOD_MONTHS,
    seasonal_months: int = WATER_USE_STL_SEASONAL_MONTHS,
    trend_months: int = WATER_USE_STL_TREND_MONTHS,
) -> pd.DataFrame:
    if period_months < 2:
        raise ValueError("STL period_months must be at least 2.")
    if seasonal_months < 7 or seasonal_months % 2 == 0:
        raise ValueError("STL seasonal_months must be an odd integer of at least 7.")
    if trend_months <= period_months or trend_months % 2 == 0:
        raise ValueError("STL trend_months must be an odd integer greater than period_months.")

    trend = {
        column: STL(
            pd.to_numeric(values[column], errors="raise").to_numpy(dtype=float),
            period=period_months,
            seasonal=seasonal_months,
            trend=trend_months,
            robust=True,
        ).fit().trend
        for column in values.columns
    }
    return pd.DataFrame(trend, index=values.index).clip(lower=0.0)


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    source: str
    normalization_group: str | None
    actor_groups: tuple[str, ...]


def _uses_water_use_features(structure: EMCStructureConfig) -> bool:
    return bool(structure.model_spec.water_use_actor_groups)


def dynamic_feature_names(structure: EMCStructureConfig) -> tuple[str, ...]:
    if _uses_water_use_features(structure):
        return DYNAMIC_FEATURES
    return HYDRO_DYNAMIC_FEATURES


def storage_feature_names(structure: EMCStructureConfig) -> tuple[str, ...]:
    return structure.model_spec.state_feature_names


def coefficient_feature_names(structure: EMCStructureConfig) -> tuple[str, ...]:
    return tuple(f"{name}_same_month_reference" for name in structure.coefficient_names)


def regional_feature_specs(structure: EMCStructureConfig) -> tuple[FeatureSpec, ...]:
    specs = [
        FeatureSpec(name, "static", name, ("hydrology", "net_loss"))
        for name in STATIC_FEATURES
    ]
    specs.extend(
        FeatureSpec(
            name,
            "forcing",
            "regional_precipitation" if name.startswith("precipitation") else name,
            ("hydrology",),
        )
        for name in HYDRO_DYNAMIC_FEATURES
    )
    if _uses_water_use_features(structure):
        water_use_actor_groups = structure.model_spec.water_use_actor_groups
        if not water_use_actor_groups:
            raise ValueError(
                f"Model {structure.model_spec.name!r} enables net-loss features "
                "but does not define water_use_actor_groups."
            )
        specs.extend(
            FeatureSpec(name, "forcing", "water_use", water_use_actor_groups)
            for name in HUMAN_DYNAMIC_FEATURES
        )
    specs.extend(
        [
            FeatureSpec("month_sin", "time", "month_sin", ("season", "outlet")),
            FeatureSpec("month_cos", "time", "month_cos", ("season", "outlet")),
        ]
    )
    for name in storage_feature_names(structure):
        groups = structure.model_spec.state_feature_actor_groups[name]
        specs.append(FeatureSpec(name, "state", name, groups))
    hydro_parameters = set(structure.model_spec.parameter_names_for_group("hydrology"))
    specs.extend(
        FeatureSpec(
            name,
            "parameter_reference",
            name,
            ("hydrology",) if parameter in hydro_parameters else (),
        )
        for parameter, name in zip(
            structure.coefficient_names,
            coefficient_feature_names(structure),
        )
    )
    return tuple(specs)



@dataclass(frozen=True)
class FeatureLayout:
    specs_per_subregion: tuple[FeatureSpec, ...]
    names_per_subregion: tuple[str, ...]
    static: slice
    dynamic: slice
    month_sin: int
    month_cos: int
    storage: slice
    coefficients: slice

    def indices_for_actor_group(self, group: str) -> tuple[int, ...]:
        return tuple(
            index
            for index, spec in enumerate(self.specs_per_subregion)
            if group in spec.actor_groups
        )


def build_feature_layout(structure: EMCStructureConfig | None = None) -> FeatureLayout:
    resolved = structure or EMCStructureConfig()
    specs = regional_feature_specs(resolved)
    dynamic_features = dynamic_feature_names(resolved)
    storage_features = storage_feature_names(resolved)
    coefficient_features = coefficient_feature_names(resolved)
    static = slice(0, len(STATIC_FEATURES))
    dynamic = slice(static.stop, static.stop + len(dynamic_features))
    month_sin = dynamic.stop
    month_cos = month_sin + 1
    storage = slice(month_cos + 1, month_cos + 1 + len(storage_features))
    coefficients = slice(storage.stop, storage.stop + len(coefficient_features))
    names = tuple(spec.name for spec in specs)
    if coefficients.stop != len(names):
        raise ValueError("Feature layout indices do not match feature names.")
    return FeatureLayout(
        specs_per_subregion=specs,
        names_per_subregion=names,
        static=static,
        dynamic=dynamic,
        month_sin=month_sin,
        month_cos=month_cos,
        storage=storage,
        coefficients=coefficients,
    )


FEATURE_LAYOUT = build_feature_layout()


@dataclass(frozen=True)
class Subregion:
    code: str
    name: str
    area_km2: float


@dataclass
class SACFeatureDataset:
    dates: pd.DatetimeIndex
    subregions: list[Subregion]
    static_features: pd.DataFrame
    dynamic_features: dict[str, pd.DataFrame]
    q_target_m3s: pd.Series
    q_actual_m3s: pd.Series
    discharge_target_mode: str = "observed"
    discharge_history_source: str = "observed"
    structure: EMCStructureConfig = field(default_factory=EMCStructureConfig)
    _subregion_codes: tuple[str, ...] = field(init=False, repr=False)
    _areas_km2: np.ndarray = field(init=False, repr=False)
    _area_fractions: np.ndarray = field(init=False, repr=False)
    _feature_layout: FeatureLayout = field(init=False, repr=False)
    _base_feature_tensor: np.ndarray = field(init=False, repr=False)
    _dynamic_tensor: np.ndarray = field(init=False, repr=False)
    _precipitation_matrix: np.ndarray = field(init=False, repr=False)
    _mean_precipitation_array: np.ndarray = field(init=False, repr=False)
    _q_target_array: np.ndarray = field(init=False, repr=False)
    _q_actual_array: np.ndarray = field(init=False, repr=False)
    _q_history_array: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._subregion_codes = tuple(region.code for region in self.subregions)
        self._areas_km2 = np.asarray([region.area_km2 for region in self.subregions], dtype=float)
        total_area = float(np.sum(self._areas_km2))
        if total_area <= 0:
            raise ValueError("Total subregion area must be positive.")
        self._area_fractions = self._areas_km2 / total_area
        self._feature_layout = build_feature_layout(self.structure)
        self._dynamic_tensor = self._build_dynamic_tensor()
        self._precipitation_matrix = self.dynamic_features["precipitation"].loc[
            self.dates,
            list(self._subregion_codes),
        ].to_numpy(dtype=float)
        self._mean_precipitation_array = np.mean(self._precipitation_matrix, axis=1)
        self._q_target_array = self.q_target_m3s.reindex(self.dates).to_numpy(dtype=float)
        self._q_actual_array = self.q_actual_m3s.reindex(self.dates).to_numpy(dtype=float)
        if self.discharge_history_source not in VALID_DISCHARGE_HISTORY_SOURCES:
            allowed = ", ".join(VALID_DISCHARGE_HISTORY_SOURCES)
            raise ValueError(
                "discharge_history_source must be one of: "
                f"{allowed}."
            )
        if np.isnan(self._q_target_array).any():
            raise ValueError("Discharge target contains missing values after alignment.")
        if np.isnan(self._q_actual_array).any():
            raise ValueError("Actual observed discharge contains missing values after alignment.")
        self._q_history_array = (
            self._q_actual_array if self.discharge_history_source == "observed" else self._q_target_array
        )
        self._base_feature_tensor = self._build_base_feature_tensor()
        for arr in [
            self._areas_km2,
            self._area_fractions,
            self._base_feature_tensor,
            self._dynamic_tensor,
            self._precipitation_matrix,
            self._mean_precipitation_array,
            self._q_target_array,
            self._q_actual_array,
            self._q_history_array,
        ]:
            arr.setflags(write=False)

    @property
    def n_subregions(self) -> int:
        return len(self.subregions)

    @property
    def subregion_codes(self) -> list[str]:
        return list(self._subregion_codes)

    @property
    def areas_km2(self) -> np.ndarray:
        return self._areas_km2

    @property
    def area_fractions(self) -> np.ndarray:
        return self._area_fractions

    @property
    def feature_names_per_subregion(self) -> list[str]:
        return list(self._feature_layout.names_per_subregion)

    @property
    def base_feature_tensor(self) -> np.ndarray:
        return self._base_feature_tensor

    @property
    def dynamic_tensor(self) -> np.ndarray:
        return self._dynamic_tensor

    @property
    def precipitation_matrix(self) -> np.ndarray:
        return self._precipitation_matrix

    @property
    def q_target_array(self) -> np.ndarray:
        return self._q_target_array

    @property
    def q_actual_array(self) -> np.ndarray:
        return self._q_actual_array

    @property
    def mean_precipitation_array(self) -> np.ndarray:
        return self._mean_precipitation_array

    def observation_feature_names(
        self,
        discharge_history_lags: tuple[int, ...] = (),
        precipitation_history_lags: tuple[int, ...] = (),
    ) -> list[str]:
        names = []
        local_names = self.feature_names_per_subregion
        for region in self.subregions:
            names.extend([f"{region.code}__{name}" for name in local_names])
        names.extend(self.discharge_history_feature_names(discharge_history_lags))
        names.extend(self.precipitation_history_feature_names(precipitation_history_lags))
        names.extend(self.global_parameter_feature_names())
        return names

    def observation_normalization_groups(
        self,
        discharge_history_lags: tuple[int, ...] = (),
        precipitation_history_lags: tuple[int, ...] = (),
    ) -> list[str | None]:
        groups = [
            spec.normalization_group
            for _region in self.subregions
            for spec in self._feature_layout.specs_per_subregion
        ]
        groups.extend(self.discharge_history_feature_names(discharge_history_lags))
        groups.extend(
            "precipitation_history"
            for _ in self.precipitation_history_feature_names(precipitation_history_lags)
        )
        groups.extend(self.global_parameter_feature_names())
        return groups

    def global_parameter_feature_names(self) -> list[str]:
        names = [
            f"{name}_same_month_reference"
            for name in self.structure.model_spec.global_parameter_names
        ]
        return names

    def discharge_history_feature_names(self, lags: tuple[int, ...]) -> list[str]:
        resolved = _validate_discharge_history_lags(lags)
        return [f"qtarget_lag{lag}_m3s" for lag in resolved]

    def discharge_history_values(self, step_index: int, lags: tuple[int, ...]) -> np.ndarray:
        resolved = _validate_discharge_history_lags(lags)
        return np.asarray(
            [self._q_history_array[max(0, int(step_index) - lag)] for lag in resolved],
            dtype=np.float32,
        )

    def precipitation_history_feature_names(self, lags: tuple[int, ...]) -> list[str]:
        resolved = _validate_precipitation_history_lags(lags)
        return [f"precipitation_mean_lag{lag}_mm" for lag in resolved]

    def precipitation_history_values(self, step_index: int, lags: tuple[int, ...]) -> np.ndarray:
        resolved = _validate_precipitation_history_lags(lags)
        return np.asarray(
            [self._mean_precipitation_array[max(0, int(step_index) - lag)] for lag in resolved],
            dtype=np.float32,
        )

    def state_vector(
        self,
        step_index: int,
        *,
        storage_values: dict[str, np.ndarray],
        same_month_reference: np.ndarray,
        global_same_month_reference: np.ndarray | None = None,
        discharge_history_lags: tuple[int, ...] = (),
        precipitation_history_lags: tuple[int, ...] = (),
    ) -> np.ndarray:
        values = self._base_feature_tensor[step_index].copy()
        expected_names = storage_feature_names(self.structure)
        if set(storage_values) != set(expected_names):
            missing = sorted(set(expected_names) - set(storage_values))
            extra = sorted(set(storage_values) - set(expected_names))
            raise ValueError(
                "Tank storage features differ from the model specification; "
                f"missing={missing}, extra={extra}."
            )
        storage_matrix = np.column_stack(
            [np.asarray(storage_values[name], dtype=np.float32) for name in expected_names]
        )
        expected_shape = (self.n_subregions, len(expected_names))
        if storage_matrix.shape != expected_shape:
            raise ValueError(
                f"Tank storage feature matrix must have shape {expected_shape}, got {storage_matrix.shape}."
        )
        values[:, self._feature_layout.storage] = storage_matrix
        values[:, self._feature_layout.coefficients] = np.asarray(same_month_reference, dtype=np.float32)
        regional = values.reshape(-1).astype(np.float32, copy=False)
        discharge_lags = self.discharge_history_values(step_index, discharge_history_lags)
        precipitation_lags = self.precipitation_history_values(step_index, precipitation_history_lags)
        global_names = self.structure.model_spec.global_parameter_names
        if global_names:
            if global_same_month_reference is None:
                raise ValueError("global_same_month_reference is required by this model.")
            global_values = np.asarray(global_same_month_reference, dtype=np.float32).reshape(-1)
            if len(global_values) != len(global_names):
                raise ValueError("Global parameter reference count does not match the model specification.")
        else:
            global_values = np.empty(0, dtype=np.float32)
        if discharge_lags.size == 0 and precipitation_lags.size == 0 and global_values.size == 0:
            return regional
        return np.concatenate([regional, discharge_lags, precipitation_lags, global_values]).astype(
            np.float32,
            copy=False,
        )

    def precipitation_at(self, step_index: int) -> np.ndarray:
        return self._precipitation_matrix[step_index]

    def forcing_at(self, step_index: int) -> dict[str, np.ndarray]:
        names = dynamic_feature_names(self.structure)
        forcing = {
            name: self._dynamic_tensor[step_index, :, feature_index]
            for feature_index, name in enumerate(names)
        }
        forcing["precipitation_mm"] = forcing["precipitation"]
        return forcing

    def q_target_at(self, step_index: int) -> float:
        return float(self._q_target_array[step_index])

    def q_actual_at(self, step_index: int) -> float:
        return float(self._q_actual_array[step_index])

    def _build_dynamic_tensor(self) -> np.ndarray:
        codes = list(self._subregion_codes)
        frames = [
            self.dynamic_features[feature].loc[self.dates, codes].to_numpy(dtype=np.float32)
            for feature in dynamic_feature_names(self.structure)
        ]
        return np.stack(frames, axis=2)

    def _build_base_feature_tensor(self) -> np.ndarray:
        n_steps = len(self.dates)
        n_regions = self.n_subregions
        layout = self._feature_layout
        n_features = len(layout.names_per_subregion)
        base = np.zeros((n_steps, n_regions, n_features), dtype=np.float32)
        static = self.static_features.loc[
            list(self._subregion_codes),
            list(STATIC_FEATURES),
        ].to_numpy(dtype=np.float32)
        base[:, :, layout.static] = static.reshape(1, n_regions, len(STATIC_FEATURES))
        base[:, :, layout.dynamic] = self._dynamic_tensor
        month_angle = 2.0 * np.pi * self.dates.month.to_numpy(dtype=np.float32) / 12.0
        base[:, :, layout.month_sin] = np.sin(month_angle).reshape(n_steps, 1)
        base[:, :, layout.month_cos] = np.cos(month_angle).reshape(n_steps, 1)
        return base


def load_feature_dataset_from_project(
    data_dir: str | Path = "data",
    *,
    structure: EMCStructureConfig | None = None,
    discharge_target: SACDischargeTargetConfig | None = None,
    discharge_history_source: str = "observed",
    water_use_ele_source: str = "volume_m3",
    water_use_ele_trend_window_months: int = WATER_USE_STL_TREND_MONTHS,
    spatial_groups: dict[str, tuple[str, ...]] | None = None,
) -> SACFeatureDataset:
    resolved_structure = structure or EMCStructureConfig()
    resolved_target = discharge_target or SACDischargeTargetConfig()
    resolved_water_use_source = str(water_use_ele_source).strip().lower()
    if resolved_water_use_source not in WATER_USE_ELE_FILES:
        allowed = ", ".join(WATER_USE_ELE_FILES)
        raise ValueError(f"water_use_ele_source must be one of: {allowed}.")
    data_dir = Path(data_dir)
    monthly_dir = data_dir / "monthly_processed"

    static = _load_static_features(find_static_attributes_path(data_dir))
    subregions = [
        Subregion(
            code=code,
            name=_subregion_name(code),
            area_km2=float(static.loc[code, "subregion_area_km2"]),
        )
        for code in static.index
    ]
    codes = [region.code for region in subregions]

    precipitation = _load_monthly_feature(
        monthly_dir / "precipitation_monthly.csv", codes, climate_name_columns=True
    )
    dates = precipitation.index
    relative_humidity = _load_monthly_feature(
        monthly_dir / "relative_humidity_monthly.csv",
        codes,
        climate_name_columns=True,
    ).reindex(dates)
    temperature = _load_monthly_feature(
        monthly_dir / "temperature_monthly.csv",
        codes,
        climate_name_columns=True,
    ).reindex(dates)
    water_use_ele = None
    if _uses_water_use_features(resolved_structure):
        water_use_ele = _load_monthly_feature(
            monthly_dir / WATER_USE_ELE_FILES[resolved_water_use_source],
            codes,
        ).reindex(dates)
    if spatial_groups is not None:
        groups = _validate_spatial_groups(spatial_groups, codes)
        areas = static.loc[codes, "subregion_area_km2"]
        static = _aggregate_static_features(static, groups, areas)
        precipitation = _aggregate_area_weighted_feature(precipitation, groups, areas)
        relative_humidity = _aggregate_area_weighted_feature(relative_humidity, groups, areas)
        temperature = _aggregate_area_weighted_feature(temperature, groups, areas)
        if water_use_ele is not None:
            if resolved_water_use_source == "depth_mm":
                water_use_ele = _aggregate_area_weighted_feature(
                    water_use_ele,
                    groups,
                    areas,
                )
            else:
                water_use_ele = _aggregate_sum_feature(water_use_ele, groups)
        codes = list(static.index)
    subregions = [
        Subregion(
            code=code,
            name=_subregion_name(code),
            area_km2=float(static.loc[code, "subregion_area_km2"]),
        )
        for code in codes
    ]

    precipitation_lag12 = precipitation.shift(12)
    precipitation_lag12.iloc[:12] = precipitation.iloc[:12].to_numpy()
    dynamic = {
        "precipitation": precipitation,
        "precipitation_lag12": precipitation_lag12,
        "relative_humidity": relative_humidity,
        "temperature": temperature,
    }
    if water_use_ele is not None:
        dynamic["water_use_ele_trend"] = stl_trend(
            water_use_ele,
            trend_months=water_use_ele_trend_window_months,
        )

    for name, frame in dynamic.items():
        if frame.isna().any().any():
            raise ValueError(f"Dynamic feature {name} contains missing values after alignment.")

    q = pd.read_csv(data_dir / "Q.csv", parse_dates=[0]).rename(columns={"Date": "date"})
    q["date"] = q["date"].dt.to_period("M").dt.to_timestamp()
    q_actual = pd.to_numeric(q.set_index("date")["Q"], errors="coerce").reindex(dates)
    if q_actual.isna().any() or not np.isfinite(q_actual.to_numpy()).all():
        raise ValueError("Q.csv does not cover the monthly feature timeline.")
    q_target = _load_discharge_target(
        data_dir,
        dates,
        q_actual,
        resolved_target,
    )

    return SACFeatureDataset(
        dates=dates,
        subregions=subregions,
        static_features=static,
        dynamic_features=dynamic,
        q_target_m3s=q_target,
        q_actual_m3s=q_actual,
        discharge_target_mode=resolved_target.mode,
        discharge_history_source=discharge_history_source,
        structure=resolved_structure,
    )


def _validate_spatial_groups(
    spatial_groups: dict[str, tuple[str, ...]],
    source_codes: list[str],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    groups = tuple((str(name), tuple(codes)) for name, codes in spatial_groups.items())
    if not groups:
        raise ValueError("spatial_groups must not be empty.")
    assigned_codes = [code for _name, codes in groups for code in codes]
    if len(set(assigned_codes)) != len(assigned_codes):
        raise ValueError("spatial_groups may not assign a source region more than once.")
    expected = set(source_codes)
    received = set(assigned_codes)
    if expected != received:
        raise ValueError(
            "spatial_groups must cover every source region exactly once; "
            f"missing={sorted(expected - received)}, unknown={sorted(received - expected)}."
        )
    return groups


def _aggregate_static_features(
    static: pd.DataFrame,
    groups: tuple[tuple[str, tuple[str, ...]], ...],
    areas: pd.Series,
) -> pd.DataFrame:
    rows: dict[str, pd.Series] = {}
    for name, codes in groups:
        group_areas = areas.loc[list(codes)]
        weights = group_areas / float(group_areas.sum())
        row = static.loc[list(codes)].mul(weights, axis=0).sum(axis=0)
        for column in static.columns:
            if column.endswith("_area_km2") or column == "subregion_area_ratio":
                row[column] = static.loc[list(codes), column].sum()
        row["subregion_area_km2"] = float(group_areas.sum())
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index").loc[:, static.columns]


def _aggregate_area_weighted_feature(
    frame: pd.DataFrame,
    groups: tuple[tuple[str, tuple[str, ...]], ...],
    areas: pd.Series,
) -> pd.DataFrame:
    values = {
        name: frame.loc[:, list(codes)].to_numpy(dtype=float)
        @ (areas.loc[list(codes)].to_numpy(dtype=float) / float(areas.loc[list(codes)].sum()))
        for name, codes in groups
    }
    return pd.DataFrame(values, index=frame.index)


def _aggregate_sum_feature(
    frame: pd.DataFrame,
    groups: tuple[tuple[str, tuple[str, ...]], ...],
) -> pd.DataFrame:
    return pd.DataFrame(
        {name: frame.loc[:, list(codes)].sum(axis=1) for name, codes in groups},
        index=frame.index,
    )


def _load_discharge_target(
    data_dir: Path,
    dates: pd.DatetimeIndex,
    q_actual: pd.Series,
    config: SACDischargeTargetConfig,
) -> pd.Series:
    if config.mode == "observed":
        return q_actual.copy()
    if config.mode != "reconstructed_no_human":
        raise ValueError(f"Unsupported discharge target mode: {config.mode!r}")

    target_path = Path(config.path or "")
    if not target_path.is_absolute():
        target_path = data_dir.resolve().parent / target_path
    if not target_path.is_file():
        raise FileNotFoundError(f"Discharge target file not found: {target_path}")

    frame = pd.read_csv(target_path)
    required = {config.date_column, config.target_column, config.actual_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Discharge target file missing required columns: {missing}")
    frame[config.date_column] = pd.to_datetime(frame[config.date_column], errors="raise")
    frame[config.date_column] = frame[config.date_column].dt.to_period("M").dt.to_timestamp()
    if frame[config.date_column].duplicated().any():
        raise ValueError("Discharge target file contains duplicate months.")
    aligned = frame.set_index(config.date_column).reindex(dates)
    target = pd.to_numeric(aligned[config.target_column], errors="coerce")
    source_actual = pd.to_numeric(aligned[config.actual_column], errors="coerce")
    if (
        target.isna().any()
        or source_actual.isna().any()
        or not np.isfinite(target.to_numpy()).all()
        or not np.isfinite(source_actual.to_numpy()).all()
    ):
        raise ValueError("Discharge target file does not fully cover the monthly feature timeline.")
    if (target < 0.0).any():
        raise ValueError("Reconstructed discharge target must be non-negative.")
    if not np.allclose(source_actual.to_numpy(), q_actual.to_numpy(), rtol=0.0, atol=1e-8):
        max_difference = float(np.max(np.abs(source_actual.to_numpy() - q_actual.to_numpy())))
        raise ValueError(
            "Discharge target actual column does not match data/Q.csv; "
            f"maximum absolute difference is {max_difference:.6g} m3/s."
        )
    target.name = "Qtarget_m3s"
    return target


def _load_static_features(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    static = raw.set_index("attribute").T
    required = set(STATIC_FEATURES) | {"subregion_area_km2"}
    missing = sorted(required.difference(static.columns))
    if missing:
        raise ValueError(f"Static attributes missing required fields: {missing}")
    return static.apply(pd.to_numeric, errors="coerce")


def _load_monthly_feature(
    path: Path,
    codes: list[str],
    *,
    climate_name_columns: bool = False,
) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df["date"] = df["date"].dt.to_period("M").dt.to_timestamp()
    df = df.set_index("date")
    out = pd.DataFrame(index=df.index)
    for code in codes:
        col = _subregion_name(code) if climate_name_columns else code
        if col not in df.columns:
            raise ValueError(f"{path.name} missing column {col!r} for subregion {code}.")
        out[code] = pd.to_numeric(df[col], errors="coerce")
    return out


def _subregion_name(code: str) -> str:
    return code.split("_", 1)[1] if "_" in code else code


def _validate_discharge_history_lags(lags) -> tuple[int, ...]:
    resolved = tuple(int(lag) for lag in lags)
    if len(set(resolved)) != len(resolved):
        raise ValueError("Discharge history lags must not contain duplicates.")
    if tuple(sorted(resolved)) != resolved:
        raise ValueError("Discharge history lags must be sorted.")
    invalid = sorted(set(resolved) - set(VALID_DISCHARGE_HISTORY_LAGS))
    if invalid:
        raise ValueError(
            f"Discharge history lags may only contain {VALID_DISCHARGE_HISTORY_LAGS}; got {invalid}."
        )
    return resolved


def _validate_precipitation_history_lags(lags) -> tuple[int, ...]:
    resolved = tuple(int(lag) for lag in lags)
    if len(set(resolved)) != len(resolved):
        raise ValueError("Precipitation history lags must not contain duplicates.")
    if tuple(sorted(resolved)) != resolved:
        raise ValueError("Precipitation history lags must be sorted.")
    if any(lag <= 0 for lag in resolved):
        raise ValueError("Precipitation history lags must contain positive integers.")
    return resolved
