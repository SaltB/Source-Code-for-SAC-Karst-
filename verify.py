"""Compare freshly generated outputs against the archived main-split results."""

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference"
CASE = "particle_state_coefficient_reconstruction_causal_persistence_mixed"
LEGACY_COLUMNS = {"highest_validation_kge_so_far", "best_validation_nse_at_best_kge_so_far"}
CURRENT_COLUMNS = {"highest_validation_selection_score_so_far", "best_validation_nse_at_selected_model_so_far"}


def read_csv(path):
    # Preserve the original binary64 value represented by each logged decimal.
    return pd.read_csv(path, float_precision="round_trip")


def compare_training(path):
    expected = read_csv(REFERENCE / "training_first20.csv").set_index("episode")
    actual = read_csv(path).set_index("episode")
    if list(actual.index) != list(range(1, 21)):
        raise ValueError("Expected exactly one ordered record for each episode from 1 to 20.")
    if set(expected) - set(actual) != LEGACY_COLUMNS or set(actual) - set(expected) != CURRENT_COLUMNS:
        raise ValueError("Unexpected training log schema. Inspect missing or extra columns.")
    common = [column for column in expected if column in actual]
    pd.testing.assert_frame_equal(expected[common], actual[common], check_exact=True)
    print(f"PASS: episodes 1-20, {len(common)} common fields, identical values and missing-value positions.")
    print("Historical-only fields:", ", ".join(sorted(LEGACY_COLUMNS)))
    print("Current-only fields:", ", ".join(sorted(CURRENT_COLUMNS)))


def compare_paper(directory):
    metadata = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    if metadata["selected_checkpoint_episode"] != 837 or metadata["assimilation_case"] != CASE:
        raise ValueError("Expected the episode 837 checkpoint and the paper's causal persistence mixture.")
    tables = directory / "tables"
    keys = ["case", "period"]
    expected = read_csv(REFERENCE / "metrics.csv").set_index(keys).sort_index()
    actual = read_csv(tables / "metrics.csv").set_index(keys).sort_index()
    pd.testing.assert_frame_equal(expected, actual, check_exact=True)
    published = read_csv(REFERENCE / "table2.csv").set_index("period")
    rows = []
    for period, start, months in (("train", "1959-01", 408), ("validation", "1993-01", 60), ("test", "1998-01", 120)):
        history = read_csv(tables / f"{period}_{CASE}.csv")
        dates = pd.DatetimeIndex(history["date"])
        if not dates.equals(pd.date_range(start, periods=months, freq="MS")):
            raise ValueError(f"Unexpected monthly coverage for {period}.")
        observed, predicted = history["Qobs_m3s"], history["Qsim_m3s"]
        if observed.isna().any() or predicted.isna().any() or (observed == 0).any():
            raise ValueError(f"Invalid data for {period} MAPE.")
        values = actual.loc[(CASE, period), ["nse", "rmse", "mae"]].to_dict()
        mape_pct = 100 * ((predicted - observed).abs() / observed.abs()).mean()
        rows.append(dict(period=period, **values, mape_pct=mape_pct))
    result = pd.DataFrame(rows).set_index("period")
    pd.testing.assert_frame_equal(published, result.round(2), check_exact=True)
    result.to_csv(directory / "table2_recomputed.csv")
    print("PASS: archived metrics match exactly. All 12 Table 2 values match at published precision.")
    print(result.to_string(float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    training = subparsers.add_parser("train20", help="Compare a fresh 20-episode log CSV.")
    training.add_argument("log", type=Path)
    paper = subparsers.add_parser("paper", help="Check a fresh evaluation directory and write its Table 2 row.")
    paper.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.mode == "train20":
        compare_training(args.log)
    else:
        compare_paper(args.directory)
