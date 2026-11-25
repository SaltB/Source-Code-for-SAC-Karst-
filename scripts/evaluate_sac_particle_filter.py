"""Recalculate main-split discharge and metrics from a saved SAC model."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sac_karst.sac.config import SACTrainingConfig
from sac_karst.sac.normalization import FeatureNormalizer
from sac_karst.sac.particle_filter import ParticleFilterConfig
from sac_karst.sac.trainer import SACTrainer
from sac_karst.sac.calibration import InitialCenterCalibration
from sac_karst.sac.metrics import discharge_metrics_table
from sac_karst.sac.parameterization import ParameterRange, SACParameterization


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--results-dir", type=Path, default=Path("paper_model"))
    source.add_argument("--run", help="Training run under results/sac/runs")
    parser.add_argument("--config", type=Path, default=Path("configs/paper_evaluation.json"))
    parser.add_argument("--checkpoint", type=Path, help="Override the selected checkpoint")
    parser.add_argument("--output-dir", type=Path, default=Path("results/paper_eval"))
    args = parser.parse_args()
    run_dir = ROOT / "results/sac/runs" / args.run if args.run else ROOT / args.results_dir
    config = load_saved_config(run_dir)
    path = ROOT / args.checkpoint if args.checkpoint else run_dir / "models/selected_checkpoint.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("version") != 1:
        raise ValueError("Unsupported checkpoint version.")
    trainer = SACTrainer(
        config.data.resolve_directory(ROOT),
        config=config,
        parameterization=load_parameterization(run_dir, config),
        normalizer=FeatureNormalizer.from_state_dict(checkpoint["normalizer"]),
    )
    agent = checkpoint["agent"]
    if agent.get("model_name") == "epikarst_matrix_conduit_klrst":
        agent["model_name"] = "epikarst_matrix_conduit_karst"
    trainer.agent.load_state_dict(agent)

    spec = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    if spec["reconstruction_causality"] != "causal" or spec["particle_start_period"] != "validation":
        raise ValueError("Main-split evaluation starts at validation and uses prior weights.")
    options = dict(spec["particle_filter"])
    options["forecast_quantiles"] = tuple(options["forecast_quantiles"])
    options["mixed_state_reconstruction"] = {
        "mixed_pseudo_observation": "pseudo_observation", "none": "prior",
    }[spec["mixed_state_reconstruction"]]
    particle_config = ParticleFilterConfig(**options)

    deterministic = trainer.evaluate_train_validation_test_deterministic()
    forecasts = trainer.evaluate_post_training_particle_filter(
        particle_config, separate_train_ensemble=spec["separate_train_ensemble"]
    )
    case = "particle_state_coefficient_reconstruction_causal"
    if particle_config.particle_forecast_weight < 1:
        case += f"_{particle_config.mixed_forecast_reference}_mixed"
    output = ROOT / args.output_dir
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for period, history in zip(("train", "validation", "test"), forecasts, strict=True):
        history.to_csv(tables / f"{period}_{case}.csv", index=False)
    pd.concat(forecasts, ignore_index=True).to_csv(tables / f"{case}.csv", index=False)
    metrics = pd.concat([
        discharge_metrics_table("deterministic", *deterministic),
        discharge_metrics_table(case, *forecasts),
    ], ignore_index=True)
    metrics.to_csv(tables / "metrics.csv", index=False)
    metadata = {
        **spec,
        "particle_filter": asdict(particle_config),
        "checkpoint": str(path),
        "selected_checkpoint_episode": int(checkpoint["episode"]),
        "assimilation_case": case,
    }
    (output / "evaluation.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(metrics.to_string(index=False))


def load_saved_config(run_dir: Path) -> SACTrainingConfig:
    paths = sorted((run_dir / "models").glob("*_config.json"))
    if not paths:
        raise FileNotFoundError(f"Saved SAC configuration not found under {run_dir / 'models'}")
    payload = json.loads(paths[0].read_text(encoding="utf-8"))
    loop = payload.get("loop", {})
    legacy_selection_tolerance = loop.pop("validation_kge_tolerance", None)
    if legacy_selection_tolerance is not None:
        loop.setdefault("validation_selection_tolerance", legacy_selection_tolerance)
        print("Mapped legacy validation_kge_tolerance to validation_selection_tolerance.")
    legacy_correction = payload.get("environment", {}).pop("storage_correction", None)
    if legacy_correction is not None:
        print("Ignoring retired storage_correction from the saved run configuration.")
    legacy_depletion_targets = payload.get("model", {}).pop("net_loss_targets", None)
    if legacy_depletion_targets is not None:
        print("Ignoring retired model.net_loss_targets from the saved run configuration.")
    _migrate_legacy_ka_config(payload)
    return SACTrainingConfig.from_dict(payload)


def _migrate_legacy_ka_config(payload: dict) -> None:
    """Map pre-``kl`` saved run metadata to the current net-loss vocabulary."""

    model = payload.get("model", {})
    if "use_anthropogenic_depletion" in model:
        model.setdefault("use_net_loss", model.pop("use_anthropogenic_depletion"))
        print("Mapped legacy model.use_anthropogenic_depletion to use_net_loss.")

    parameterization = payload.get("parameterization", {})
    coefficient_bounds = parameterization.get("coefficient_bounds", {})
    if "ka" in coefficient_bounds:
        coefficient_bounds.setdefault("kl", coefficient_bounds.pop("ka"))
        print("Mapped legacy parameterization.coefficient_bounds.ka to kl.")
    if "natural_period_ka" in parameterization:
        parameterization.setdefault(
            "natural_period_kl", parameterization.pop("natural_period_ka")
        )
        print("Mapped legacy parameterization.natural_period_ka to kl.")

    environment = payload.get("environment", {})
    for name in ("same_month_update_rate", "same_month_max_update_rate"):
        rates = environment.get(name)
        if isinstance(rates, dict) and "ka" in rates:
            rates.setdefault("kl", rates.pop("ka"))
            print(f"Mapped legacy environment.{name}.ka to kl.")

    agent = payload.get("agent", {})
    if "ka_season_weight" in agent:
        agent.setdefault("kl_season_weight", agent.pop("ka_season_weight"))
        print("Mapped legacy agent.ka_season_weight to kl_season_weight.")


def load_parameterization(
    run_dir: Path,
    config: SACTrainingConfig,
) -> SACParameterization:
    path = run_dir / "tables" / "sac_parameterization.csv"
    table = pd.read_csv(path).set_index("name")
    if "ka" in table.index and "kl" not in table.index:
        table = table.rename(index={"ka": "kl"})
        print("Mapped legacy sac_parameterization row 'ka' to 'kl'.")
    action_names = config.model.action_parameter_names
    storage_names = config.model.model_spec.initial_storage_names
    required = list(action_names) + list(storage_names)
    missing = sorted(set(required) - set(table.index))
    if missing:
        raise ValueError(f"Saved parameterization is missing rows: {missing}")
    calibration = InitialCenterCalibration(
        values={},
        summary=pd.DataFrame(),
        natural_hydrograph=pd.DataFrame(),
        grid_search=pd.DataFrame(),
        refinement=pd.DataFrame(),
    )
    return SACParameterization(
        initial_coefficients={name: float(table.at[name, "initial"]) for name in action_names},
        initial_storages_mm={name: float(table.at[name, "initial"]) for name in storage_names},
        bounds={
            name: ParameterRange(
                lower=float(table.at[name, "sac_lower"]),
                upper=float(table.at[name, "sac_upper"]),
            )
            for name in action_names
        },
        search_bounds={
            name: ParameterRange(
                lower=float(table.at[name, "search_lower"]),
                upper=float(table.at[name, "search_upper"]),
            )
            for name in action_names
        },
        structure=config.model,
        calibration=calibration,
    )


if __name__ == "__main__":
    main()
