from __future__ import annotations

import sys
from pathlib import Path
import argparse
import csv
from dataclasses import replace
from datetime import datetime
import json
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SAC_RUNS_DIR = ROOT / "results" / "sac" / "runs"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sac_karst.sac.config import SACTrainingConfig
from sac_karst.sac.trainer import SACTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SAC training.")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the SAC-Karst training configuration.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume from the newest checkpoints/episode_XXXX.pt in the selected run. "
            "Use with --run to choose a run, or omit --run to use config.run_name."
        ),
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help=(
            "Total target episode count for this run, not the number of extra episodes. "
            "When resuming, set this higher than the checkpoint episode to continue training."
        ),
    )
    parser.add_argument(
        "--run",
        type=str,
        default=None,
        help=(
            "Run folder name under results/sac/runs. Invalid filesystem characters are replaced. "
            "If omitted, config.run_name is used."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete and replace an existing run directory. This is only valid for new runs, not --resume.",
    )
    args = parser.parse_args()
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite cannot be used together.")
    return args


def main() -> None:
    args = parse_args()
    config, config_path = load_training_config(args.config)
    if args.episodes is not None:
        config = replace(config, loop=replace(config.loop, episodes=args.episodes))
    run_name, output_dir, resume_checkpoint = resolve_training_run(args, config)
    prepare_run_output(output_dir, args)
    write_run_metadata(output_dir, run_name, config, config_path)

    trainer = SACTrainer(config.data.resolve_directory(ROOT), config=config)
    tables = output_dir / "tables"
    trainer.train_env.parameterization.summary_frame().to_csv(
        tables / "sac_parameterization.csv", index=False
    )
    result = trainer.train(
        output_dir=output_dir,
        resume_checkpoint=resume_checkpoint,
        evaluate_test_during_training=config.loop.evaluate_test_during_training,
    )

    print(result.training_log.tail(10).to_string(index=False))
    scaled_selection = config.selection.scale_validation_amplitude
    selected_metric = "scaled_nse" if scaled_selection else trainer.validation_selection_metric
    metric_suffix = "nse" if scaled_selection else selected_metric
    selected_value = getattr(result, f"best_validation_{metric_suffix}")
    print(
        f"Best validation {selected_metric.upper()}: "
        f"{selected_value:.4f} at episode {result.best_validation_episode}"
    )
    metric_basis = " (scaled target)" if scaled_selection else ""
    print(f"Validation RMSE at selected episode{metric_basis}: {result.best_validation_rmse:.4f}")
    print(f"Validation NSE at selected episode{metric_basis}: {result.best_validation_nse:.4f}")
    print(f"Validation KGE at selected episode{metric_basis}: {result.best_validation_kge:.4f}")
    if scaled_selection and result.best_validation_episode > 0:
        raw_nse = result.training_log.loc[
            result.training_log["episode"] == result.best_validation_episode, "val_nse"
        ].iloc[0]
        print(f"Raw validation NSE at selected episode: {raw_nse:.4f}")
    print(f"Default model checkpoint: {output_dir / 'models' / 'actor_best.pt'}")
    latest_checkpoint = find_latest_checkpoint(output_dir / "checkpoints", required=False)
    print(f"Latest training checkpoint: {latest_checkpoint if latest_checkpoint is not None else 'none'}")
    print(f"Run: {run_name}")
    print(f"Output directory: {output_dir}")


def load_training_config(config_path: Path) -> tuple[SACTrainingConfig, Path]:
    resolved_path = _project_path(config_path)
    return SACTrainingConfig.from_json(resolved_path), resolved_path


def _project_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def resolve_training_run(args: argparse.Namespace, config: SACTrainingConfig) -> tuple[str, Path, Path | None]:
    run_name = sanitize_run_name(args.run if args.run is not None else config.run_name)
    output_dir = SAC_RUNS_DIR / run_name
    if args.resume:
        return run_name, output_dir, find_latest_checkpoint(output_dir / "checkpoints")

    return run_name, output_dir, None


def prepare_run_output(output_dir: Path, args: argparse.Namespace) -> None:
    if args.resume or not output_dir.exists():
        return
    if not getattr(args, "overwrite", False):
        raise FileExistsError(
            f"Run output already exists: {output_dir}. "
            "Use --resume to continue it, --overwrite to replace it, or choose a new --run name."
        )
    root = SAC_RUNS_DIR.resolve()
    target = output_dir.resolve()
    if not _is_relative_to(target, root):
        raise ValueError(f"Refusing to overwrite output outside the SAC runs directory: {output_dir}")
    shutil.rmtree(target)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def sanitize_run_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name.strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = cleaned.strip("._-")
    if not cleaned:
        raise ValueError("Run name cannot be empty.")
    return cleaned


def write_run_metadata(
    output_dir: Path,
    run_name: str,
    config: SACTrainingConfig,
    config_path: Path | None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "run_name": run_name,
        "created_or_updated_at": datetime.now().isoformat(timespec="seconds"),
        "config_path": "" if config_path is None else str(config_path),
        "config_run_name": config.run_name,
    }
    with (output_dir / "run.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    summary_path = output_dir / "tables" / "config_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "value"])
        for key, value in flatten_config(config.to_dict()).items():
            writer.writerow([key, value])


def flatten_config(payload: dict, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in payload.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(flatten_config(value, full_key))
        elif isinstance(value, (list, tuple)):
            out[full_key] = ",".join(str(item) for item in value)
        else:
            out[full_key] = "" if value is None else str(value)
    return out


def find_latest_checkpoint(checkpoints_dir: Path, *, required: bool = True) -> Path | None:
    candidates = [path for path in checkpoints_dir.glob("episode_*.pt") if _checkpoint_episode(path) >= 0]
    candidates = sorted(candidates, key=_checkpoint_episode)
    if candidates:
        return candidates[-1]
    if required:
        raise FileNotFoundError(f"No numbered SAC checkpoint found in {checkpoints_dir}.")
    return None


def _checkpoint_episode(path: Path) -> int:
    stem = path.stem
    try:
        return int(stem.split("_", 1)[1])
    except (IndexError, ValueError):
        return -1


if __name__ == "__main__":
    main()
